"""Current execution-evidence linkage and legacy reconciliation helpers."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Tuple

from ...services.execution_evidence import (
    execution_is_current_receipt,
    finding_record_has_current_receipt,
)
from ...services.report.artifacts import (
    eligible_artifacts,
    verified_artifact_bytes,
)


# Model-context presentation of findings is bounded separately from the
# evidence denominator. Statistic collection must see every finding; a prompt
# catalog still has to stay inside a model's context window.
_MAX_CATALOG_FINDINGS = 40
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


def _clear_receipt_statistics(result: Dict[str, Any]) -> None:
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


def _finding_records_present(result: Dict[str, Any]) -> bool:
    """Whether this result explicitly carries a finding-record collection.

    ``None`` and ``[]`` are different evidence states: the former is an older
    result with no linkage data (unknown), the latter is an explicit empty
    collection (0/0, also unknown but visibly measured).
    """
    return isinstance(result.get("finding_records"), list)


def _finding_fingerprint(record: Dict[str, Any]) -> str:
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


def _stable_finding_id(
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
            "record": json.loads(_finding_fingerprint(record)),
            "occurrence": int(occurrence),
        },
        sort_keys=True,
        ensure_ascii=False,
        default=str,
    )
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    return f"finding-{digest[:32]}"


def _record_identity_mismatch(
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


def _execution_identity_mismatch(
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


def _receipt_counts(
    finding_records: Iterable[Dict[str, Any]],
) -> Tuple[int, int]:
    total = linked = 0
    for record in finding_records:
        total += 1
        linked += finding_record_has_current_receipt(record)
    return linked, total


def _apply_receipt_counts(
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
        linked, total = _receipt_counts(finding_records)
    result["evidence_linked_count"] = linked
    result["evidence_total_count"] = total
    if total is None or total == 0:
        return None
    return linked == total


def _identity_context(analysis_state, plan) -> Dict[str, Any]:
    # Generation/cohort values remain observations on receipts and artifacts;
    # they are not active-value equality gates for current-plan progress.
    return {
        "round_number": int(getattr(analysis_state, "current_round", 0) or 0),
        "lineage_id": getattr(analysis_state, "restore_branch_id", None) or "main",
        "plan_id": str(getattr(plan, "id", "") or ""),
        "adata_source_preparation_id": (
            str(getattr(plan, "adata_source_preparation_id", "") or "") or None
        ),
    }


def _matches_current_identity(
    item: Any,
    identity: Dict[str, Any],
    *,
    require_plan: bool = True,
) -> bool:
    if int(getattr(item, "round_number", 0) or 0) != identity["round_number"]:
        return False
    if (getattr(item, "lineage_id", None) or "main") != identity["lineage_id"]:
        return False
    if require_plan and str(getattr(item, "plan_id", "") or "") != identity["plan_id"]:
        return False
    return True


def _collect_current_evidence(
    analysis_state,
    result: Dict[str, Any],
    identity: Dict[str, Any],
) -> Dict[str, Any]:
    executions = [
        item for item in (getattr(analysis_state, "code_history", None) or [])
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
    figures = [
        item for item in eligible_artifacts(
            getattr(analysis_state, "publication_figures", None) or [],
            state=analysis_state,
        )
        if _matches_current_identity(item, identity)
    ][-30:]
    execution_ids = {item.id for item in executions}
    tables = [
        item
        for item in (getattr(analysis_state, "publication_tables", None) or [])
        if _matches_current_identity(item, identity)
        and str(getattr(item, "producer_status", "published")) == "published"
        and bool(getattr(item, "is_current", True))
        and getattr(item, "invalidated_at", None) is None
        and str(getattr(item, "source_execution_id", "") or "") in execution_ids
        and verified_artifact_bytes(
            Path(str(getattr(item, "csv_path", "") or "")),
            item,
            kind="table",
        ) is not None
    ][-30:]

    finding_records = []
    finding_records_present = _finding_records_present(result)
    occurrence_by_fingerprint: Dict[str, int] = {}
    if finding_records_present:
        # One pass over the whole current round. The old ``[-40:]`` slice made
        # the denominator depend on report order: an early finding that lacked
        # a receipt disappeared instead of making the round unverified.
        for raw in result.get("finding_records") or []:
            if not isinstance(raw, dict) or not str(raw.get("text") or "").strip():
                continue
            record = raw
            fingerprint = _finding_fingerprint(record)
            occurrence = occurrence_by_fingerprint.get(fingerprint, 0)
            occurrence_by_fingerprint[fingerprint] = occurrence + 1
            record["id"] = _stable_finding_id(record, identity, occurrence)
            # An explicit positive round that differs from the current one is
            # an older row, not a finding of this round. It cannot enter this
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
                if (
                    record_round is not None
                    and record_round == identity["round_number"]
                ):
                    mismatch_reason = _record_identity_mismatch(record, identity)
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
                mismatch_reason = _record_identity_mismatch(record, identity)

            if mismatch_reason:
                record["identity_status"] = "mismatch"
                record["identity_reason"] = mismatch_reason
            else:
                record.pop("identity_status", None)
                record.pop("identity_reason", None)
            finding_records.append(record)
    return {
        "executions": executions,
        "figures": figures,
        "tables": tables,
        "finding_records": finding_records,
        "finding_records_present": finding_records_present,
        "identity": identity,
    }


def _build_catalog(
    analysis_state,
    plan,
    identity: Dict[str, Any],
    evidence: Dict[str, Any],
) -> Dict[str, Any]:
    executions = evidence["executions"]
    finding_records = evidence["finding_records"]
    figures = evidence["figures"]
    tables = evidence["tables"]
    return {
        "session_id": str(getattr(analysis_state, "id", "") or ""),
        **identity,
        "plan_steps": [
            {
                "id": int(step.id),
                "title": str(step.title)[:500],
                "method": str(step.method)[:1500],
                "input": str(step.input)[:1000],
                "expected_output": str(step.expected_output)[:1500],
                "rationale": str(step.rationale)[:1500],
                "figure_requirements": [
                    requirement.model_dump(mode="json")
                    for requirement in (
                        getattr(step, "figure_requirements", None) or []
                    )
                ],
            }
            for step in plan.steps
        ],
        "executions": [
            {
                "id": item.id,
                "description": next((
                    str(getattr(step, "code_description", "") or "")
                    for step in reversed(
                        getattr(analysis_state, "analysis_log", None) or []
                    )
                    if getattr(step, "execution_id", None) == item.id
                ), "")[:1000],
                "code": str(getattr(item, "code", "") or "")[:2500],
                "output": str(getattr(item, "output", "") or "")[-2500:],
                "candidate_plan_step_ids": list(
                    getattr(item, "plan_step_ids", None) or []
                ),
                "execution_purpose": getattr(item, "execution_purpose", None),
                "persistent_outputs": list(
                    getattr(item, "realized_persistent_outputs", None) or []
                ),
            }
            for item in executions
        ],
        # Prompt catalog only. All findings remain in the denominator and in
        # the persisted reconciliation record; this slice controls the size of
        # the model-facing evidence block.
        "findings": [
            {
                "id": record["id"],
                "text": str(record.get("text") or "")[:2000],
                "modality": record.get("modality"),
                "candidate_execution_ids": list(
                    record.get("candidate_evidence_execution_ids")
                    or record.get("evidence_execution_ids")
                    or []
                )[:_MAX_CANDIDATE_EXECUTIONS],
            }
            for record in finding_records[:_MAX_CATALOG_FINDINGS]
        ],
        "figures": [
            {
                "id": item.id,
                "name": str(item.name)[:300],
                "description": str(item.description)[:2000],
                "figure_type": str(item.figure_type)[:200],
                "source_execution_id": item.source_execution_id,
                "submitted_plan_step_id": item.submitted_plan_step_id,
                "plan_requirement_key": item.plan_requirement_key,
            }
            for item in figures
        ],
        "tables": [
            {
                "id": item.id,
                "name": str(item.name)[:300],
                "description": str(item.description)[:2000],
                "columns": list(item.columns)[:80],
                "source_execution_id": item.source_execution_id,
                "candidate_plan_step_ids": list(item.plan_step_ids),
            }
            for item in tables
        ],
    }


def _fallback_decision(plan, error: Exception) -> Dict[str, Any]:
    reason = f"Supervisor reconciliation unavailable: {error}"
    return {
        "links": [
            {
                "plan_step_id": int(step.id),
                "status": "unverified",
                "execution_ids": [],
                "finding_ids": [],
                "figure_ids": [],
                "table_ids": [],
                "reason": reason,
            }
            for step in plan.steps
        ],
        "overall_reason": reason,
        "parse_failed": True,
    }


def _normalize_links(
    decision: Dict[str, Any],
    plan,
    evidence: Dict[str, list[Any]],
) -> list[Dict[str, Any]]:
    valid_ids = {
        "execution_ids": {item.id for item in evidence["executions"]},
        "finding_ids": {item["id"] for item in evidence["finding_records"]},
        "figure_ids": {item.id for item in evidence["figures"]},
        "table_ids": {item.id for item in evidence["tables"]},
    }
    artifact_sources = {
        "figure_ids": {
            item.id: str(getattr(item, "source_execution_id", "") or "")
            for item in evidence["figures"]
        },
        "table_ids": {
            item.id: str(getattr(item, "source_execution_id", "") or "")
            for item in evidence["tables"]
        },
    }
    valid_steps = {int(step.id) for step in plan.steps}
    links = []
    for raw in decision.get("links") or []:
        if not isinstance(raw, dict):
            continue
        try:
            step_id = int(raw.get("plan_step_id"))
        except (TypeError, ValueError):
            continue
        if step_id not in valid_steps:
            continue
        status = str(raw.get("status") or "unverified")
        if status not in {"evidenced", "partial", "unverified"}:
            status = "unverified"
        link = {
            "plan_step_id": step_id,
            "status": status,
            "reason": str(raw.get("reason") or "")[:2000],
        }
        for field_name, allowed in valid_ids.items():
            link[field_name] = [
                str(value) for value in (raw.get(field_name) or [])
                if str(value) in allowed
            ][:40]
        linked_sources = [
            artifact_sources[field_name].get(artifact_id, "")
            for field_name in ("figure_ids", "table_ids")
            for artifact_id in link[field_name]
        ]
        link["execution_ids"] = list(dict.fromkeys(
            link["execution_ids"]
            + [
                source_id for source_id in linked_sources
                if source_id in valid_ids["execution_ids"]
            ]
        ))[:40]
        objective_ids = (
            link["execution_ids"] + link["figure_ids"] + link["table_ids"]
        )
        if status == "evidenced" and not link["execution_ids"]:
            link.update({
                "status": "unverified",
                "finding_ids": [],
                "reason": (
                    "No valid current execution receipt remained after host "
                    "validation; a finding or artifact without its producer "
                    "receipt cannot establish complete plan evidence."
                ),
            })
        elif status != "unverified" and not objective_ids:
            link.update({
                "status": "unverified",
                "finding_ids": [],
                "reason": (
                    "No valid current execution or registered artifact identity "
                    "remained after host validation; finding prose alone cannot "
                    "establish plan evidence."
                ),
            })
        links.append(link)
    linked_steps = {item["plan_step_id"] for item in links}
    for step_id in sorted(valid_steps - linked_steps):
        links.append({
            "plan_step_id": step_id,
            "status": "unverified",
            "execution_ids": [],
            "finding_ids": [],
            "figure_ids": [],
            "table_ids": [],
            "reason": "No Supervisor semantic decision was available.",
        })
    return links


def _apply_links(
    analysis_state,
    result: Dict[str, Any],
    evidence: Dict[str, Any],
    links: list[Dict[str, Any]],
    plan_id: str,
) -> None:
    finding_records = evidence["finding_records"]
    finding_by_id = {item["id"]: item for item in finding_records}
    table_by_id = {item.id: item for item in evidence["tables"]}
    for record in finding_records:
        candidates = list(
            record.get("candidate_evidence_execution_ids")
            or record.get("evidence_execution_ids")
            or []
        )
        record.update({
            "candidate_evidence_execution_ids": candidates[:_MAX_CANDIDATE_EXECUTIONS],
            "evidence_execution_ids": [],
            "evidence_status": "unverified",
            "confirmed_plan_step_ids": [],
            "semantic_status": "unverified",
        })
    for link in links:
        for finding_id in link["finding_ids"]:
            record = finding_by_id.get(finding_id)
            if record is None:
                continue
            if record.get("identity_status") in {"mismatch", "foreign_round"}:
                # A semantically plausible link cannot repair a finding whose
                # round/lineage/plan/source identity belongs elsewhere.
                continue
            if link["status"] == "evidenced":
                record["confirmed_plan_step_ids"] = sorted(set(
                    list(record.get("confirmed_plan_step_ids") or [])
                    + [link["plan_step_id"]]
                ))
                record["semantic_status"] = "evidenced"
                if link["execution_ids"]:
                    record["evidence_execution_ids"] = sorted(set(
                        list(record.get("evidence_execution_ids") or [])
                        + list(link["execution_ids"])
                    ))[:_MAX_CANDIDATE_EXECUTIONS]
                    record["evidence_status"] = "verified"
            elif record.get("semantic_status") != "evidenced":
                record["semantic_status"] = "partial"
        for table_id in link["table_ids"]:
            table = table_by_id.get(table_id)
            if table is not None and link["status"] == "evidenced":
                table.plan_step_ids = sorted(set(
                    list(table.plan_step_ids) + [link["plan_step_id"]]
                ))
                table.plan_binding_status = "confirmed"
                table.plan_binding_reason = link["reason"]

    verified_ids = sorted({
        str(value)
        for record in finding_records
        if finding_record_has_current_receipt(record)
        and record.get("semantic_status") == "evidenced"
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
    _sync_analysis_log(analysis_state, finding_records)

    records_verified = bool(finding_records) and all(
        item.get("evidence_status") == "verified"
        and item.get("semantic_status") == "evidenced"
        for item in finding_records
    )
    # Receipt linkage and the semantic plan verdict are independent. The
    # gate below still reports the semantic result; the public evidence verdict
    # follows the receipt counts only.
    finding_records_present = evidence.get("finding_records_present")
    if finding_records_present is None:
        finding_records_present = _finding_records_present(result)
    result["evidence_verified"] = _apply_receipt_counts(
        result,
        finding_records,
        present=finding_records_present,
    )
    gates = [
        item for item in (result.get("evidence_gate_findings") or [])
        if not (
            isinstance(item, dict)
            and item.get("gate") == "supervisor-plan-evidence"
        )
    ]
    if finding_records and not records_verified:
        gates.append({
            "gate": "supervisor-plan-evidence",
            "rule_id": "scai-native/supervisor-plan-evidence",
            "detail": (
                "One or more findings could not be semantically reconciled "
                "to current execution evidence. They remain retained as "
                "unverified observations for PI and report disclosure."
            ),
            "subject": plan_id,
            "severity": "advise",
            "rejection_count": 0,
            "rejection_limit": 0,
            "forced_release": False,
        })
    result["evidence_gate_findings"] = gates
    # Advisory reconciliation observations stay visible to the PI without
    # changing workflow status. Preserve only an already-recorded operational
    # degradation (for example a Supervisor force-stop) or a forced release.
    result["evidence_gate_degraded"] = bool(
        result.get("evidence_gate_degraded")
        or any(
            item.get("forced_release")
            for item in gates
            if isinstance(item, dict)
        )
    )


def _apply_execution_links(
    analysis_state,
    result: Dict[str, Any],
    evidence: Dict[str, Any],
    plan_id: str,
) -> None:
    """Verify finding-to-execution identity without making a scientific verdict."""
    finding_records = evidence["finding_records"]
    eligible_ids = {
        str(item.id) for item in evidence["executions"] if str(item.id)
    }
    all_executions_by_id = {
        str(item.id): item
        for item in (getattr(analysis_state, "code_history", None) or [])
        if str(getattr(item, "id", "") or "")
    }
    # The presence flag was measured together with the evidence collection.
    # Reuse it instead of re-deriving the same fact from the result dict.
    finding_records_present = evidence.get("finding_records_present")
    if finding_records_present is None:
        finding_records_present = _finding_records_present(result)
    identity = evidence.get("identity")
    if identity is None:
        identity = _identity_context(
            analysis_state, getattr(analysis_state, "current_plan", None)
        )
        identity["plan_id"] = str(plan_id or "")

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
                            + _execution_identity_mismatch(execution, identity)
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
            # Execution identity is objective. Whether the execution scientifically
            # completes a plan step remains a PI decision.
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
    _sync_analysis_log(analysis_state, finding_records)

    records_verified = _apply_receipt_counts(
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


def _sync_analysis_log(analysis_state, finding_records: list[dict]) -> None:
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


async def reconcile_plan_evidence(
    workflow,
    analysis_state,
    result: Dict[str, Any],
) -> Dict[str, Any]:
    """Bind findings to current successful receipts without an LLM verdict."""
    plan = getattr(analysis_state, "current_plan", None)
    if plan is None or not getattr(plan, "steps", None):
        # No plan means no finding can be checked against a current step.
        # Clear any statistics inherited from a cached earlier pass instead of
        # reporting them as this round's measured verdict.
        _clear_receipt_statistics(result)
        return {}
    identity = _identity_context(analysis_state, plan)
    evidence = _collect_current_evidence(analysis_state, result, identity)
    _apply_execution_links(
        analysis_state,
        result,
        evidence,
        identity["plan_id"],
    )
    return {}
