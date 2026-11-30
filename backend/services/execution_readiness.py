"""Execution readiness assessed at real workflow owners, never from prose."""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from typing import Any, Dict, Iterable, List, Optional

from backend.models.schema_parts.cohort import DirectionDiscoveryReadiness
from backend.services.lineage_visibility import record_visible_for_state
from backend.workflow.helpers import (
    WorkflowSupersededError,
    WorkflowTerminatedError,
)


@dataclass(frozen=True)
class ReadinessResult:
    ready: bool
    missing: List[str] = field(default_factory=list)
    assessed_empty: bool = False
    prepared: Optional[Any] = None
    stage: str = ""
    fingerprint: str = ""


def _stable_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def _fingerprint(value: Any) -> str:
    return hashlib.sha256(_stable_json(value).encode("utf-8")).hexdigest()


def _lineage(state: Any) -> str:
    return str(getattr(state, "restore_branch_id", None) or "main")


def _successful_receipts(
    state: Any,
    *,
    plan_ids: Iterable[str],
    round_number: int,
    lineage_id: str,
) -> List[Any]:
    allowed_plans = {str(item) for item in plan_ids if str(item)}
    result = []
    for receipt in getattr(state, "code_history", None) or []:
        if str(getattr(receipt, "plan_id", "") or "") not in allowed_plans:
            continue
        if int(getattr(receipt, "round_number", -1) or -1) != int(round_number):
            continue
        if str(getattr(receipt, "lineage_id", None) or "main") != lineage_id:
            continue
        if str(getattr(receipt, "execution_status", "") or "") != "succeeded":
            continue
        if getattr(receipt, "error", None):
            continue
        result.append(receipt)
    return result


def _pending_review(state: Any) -> Dict[str, Any]:
    pending = getattr(getattr(state, "round_loop", None), "pending_execution_review", None)
    return dict(pending.review or {}) if pending is not None else {}


def _work_done(review: Dict[str, Any]) -> List[Dict[str, Any]]:
    values = review.get("work_done")
    if not isinstance(values, list):
        return []
    return [dict(item) for item in values if isinstance(item, dict)]


def _cited_work_done(
    work_done: Iterable[Dict[str, Any]],
    receipts: List[Any],
) -> List[Dict[str, Any]]:
    by_id = {str(getattr(receipt, "id", "") or ""): receipt for receipt in receipts}
    cited = []
    for item in work_done:
        ids = item.get("execution_ids")
        if not isinstance(ids, list) or not ids:
            continue
        if any(str(value) not in by_id for value in ids):
            continue
        cited.append(item)
    return cited


def _annotation_coverage_facts(
    state: Any, plan_id: str, receipts: List[Any],
) -> List[str]:
    missing: List[str] = []
    annotation = getattr(state, "annotation_state", None)
    if annotation is None:
        return ["Stage 1 annotation payload is missing"]
    source = getattr(annotation, "annotation_source", None)
    if not isinstance(source, dict) or not source.get("partition_digest"):
        missing.append(
            "annotation source has no partition digest matching the observed partition"
        )
    elif source.get("preparation_id"):
        observed_preparations = {
            str(getattr(receipt, "adata_source_preparation_id", "") or "")
            for receipt in receipts
            if str(getattr(receipt, "adata_source_preparation_id", "") or "")
        }
        if (
            observed_preparations
            and str(source.get("preparation_id"))
            not in observed_preparations
        ):
            missing.append(
                "the annotation source preparation does not match the observed "
                "successful QC/clustering source"
            )
    clusters = list(getattr(annotation, "cluster_annotations", None) or [])
    if not clusters:
        missing.append("no labelled cluster inventory was recorded")
    record = getattr(state, "annotation_record", None)
    if record is None:
        missing.append("the confirmed annotation record is missing")
    elif not bool(getattr(annotation, "confirmed", False)) and not bool(
        getattr(record, "auto_confirmed", False)
    ):
        missing.append("the annotation gate was not confirmed")
    record_source = getattr(record, "annotation_source", None) if record else None
    if record is not None:
        if not isinstance(record_source, dict) or not record_source.get(
            "partition_digest"
        ):
            missing.append(
                "the confirmed annotation record has no partition digest"
            )
        elif isinstance(source, dict) and str(
            record_source.get("partition_digest")
        ) != str(source.get("partition_digest") or ""):
            missing.append(
                "the confirmed annotation record does not match the observed partition"
            )
        record_preparation = (
            str(record_source.get("preparation_id") or "")
            if isinstance(record_source, dict) else ""
        )
        observed_preparations = {
            str(getattr(receipt, "adata_source_preparation_id", "") or "")
            for receipt in receipts
            if str(getattr(receipt, "adata_source_preparation_id", "") or "")
        }
        if (
            record_preparation
            and observed_preparations
            and record_preparation not in observed_preparations
        ):
            missing.append(
                "the confirmed annotation source preparation does not match "
                "the observed successful QC/clustering source"
            )
    for cluster in clusters:
        cluster_id = str(getattr(cluster, "cluster_id", "") or "")
        if not str(getattr(cluster, "cell_type", "") or "").strip():
            missing.append(f"cluster {cluster_id or '?'} has no label")
        if not list(getattr(cluster, "key_markers", None) or []):
            missing.append(f"cluster {cluster_id or '?'} has no marker evidence")
    recorded_entries = {
        str(getattr(item, "cluster_id", "") or ""): item
        for item in (getattr(record, "clusters", None) or [])
    } if record is not None else {}
    recorded = set(recorded_entries)
    live = {str(getattr(item, "cluster_id", "") or "") for item in clusters}
    # This inventory is emitted by the selected AnnData introspection owner.
    # The five-category display summary and model-submitted marker keys cannot
    # establish complete coverage of the actual partition.
    observed_ids = source.get("observed_cluster_ids") if isinstance(source, dict) else None
    if not isinstance(observed_ids, list) or not observed_ids:
        missing.append("the complete host-observed cluster inventory is missing")
    elif {str(value) for value in observed_ids} != live:
        missing.append(
            "the labelled annotation subset does not match the observed partition"
        )
    if record is not None:
        if not recorded:
            missing.append(
                "the confirmed annotation record does not cover the full observed "
                "cluster inventory"
            )
        elif recorded != live:
            missing.append(
                "the confirmed annotation record does not cover the full observed "
                "cluster inventory"
            )
        for cluster_id, entry in recorded_entries.items():
            if not str(getattr(entry, "final_cell_type", "") or "").strip():
                missing.append(
                    f"confirmed cluster {cluster_id or '?'} has no final label"
                )
            if not list(getattr(entry, "key_markers", None) or []):
                missing.append(
                    f"confirmed cluster {cluster_id or '?'} has no marker evidence"
                )
    return missing


def assess_batch_close_readiness(
    state: Any,
    *,
    plan: Any,
    stage: str,
    round_number: int,
) -> ReadinessResult:
    """Assess technical work-done facts for the current close proposal."""
    plan_id = str(getattr(plan, "id", "") or "")
    lineage = _lineage(state)
    plan_ids = {plan_id}
    for candidate in getattr(state, "plan_versions", None) or []:
        if (
            str(getattr(candidate, "stage", "") or "")
            == str(getattr(plan, "stage", "") or "")
            and str(getattr(candidate, "branch_id", None) or "main") == lineage
            and str(getattr(candidate, "status", "") or "") == "approved"
        ):
            plan_ids.add(str(getattr(candidate, "id", "") or ""))
    receipts = _successful_receipts(
        state, plan_ids=plan_ids, round_number=round_number,
        lineage_id=lineage,
    )
    review = _pending_review(state)
    work_done = _work_done(review)
    if stage == "stage1":
        missing: List[str] = []
        cited = _cited_work_done(work_done, receipts)
        if not cited:
            missing.append(
                "the close proposal does not cite successful QC/clustering receipts "
                "from this stage and lineage"
            )
        else:
            qc_items = {
                index for index, item in enumerate(cited)
                if str(item.get("kind") or "").casefold() == "qc"
            }
            clustering_items = {
                index for index, item in enumerate(cited)
                if str(item.get("kind") or "").casefold() == "clustering"
            }
            if not qc_items:
                missing.append("no receipt-cited QC work-done fact was recorded")
            if not clustering_items:
                missing.append("no receipt-cited clustering work-done fact was recorded")
            if qc_items and qc_items == clustering_items:
                missing.append(
                    "QC and clustering must be cited as separate work-done facts"
                )
        missing.extend(
            _annotation_coverage_facts(state, plan_id, receipts)
        )
        return ReadinessResult(
            ready=not missing,
            missing=missing[:40],
            stage=stage,
            fingerprint=_fingerprint([
                plan_id, round_number, lineage,
                [str(getattr(item, "id", "")) for item in receipts],
                work_done,
            ]),
        )

    # Direction-round completion: every dispatch is terminal and the last review
    # is a close.  Direction-discovery evidence is assessed by prepare below.
    from backend.services.execution_cycles import (
        active_dispatch_for_plan, dispatch_records,
    )

    scope = f"r{round_number}:{stage}"
    active = [
        record for record in dispatch_records(state, budget_scope=scope)
        if record_visible_for_state(record, state)
        and str(record.state or "") in {"dispatched", "executing"}
    ]
    missing = (
        ["an execution dispatch is still active in this scope"] if active else []
    )
    pending_row = getattr(
        getattr(state, "round_loop", None), "pending_execution_review", None,
    )
    terminal_gaps = []
    for record in dispatch_records(state, budget_scope=scope):
        if not record_visible_for_state(record, state):
            continue
        if str(record.state or "") not in {
            "completed", "failed", "cancelled",
        }:
            continue
        dispatch_id = str(record.dispatch_id or "")
        is_current_proposal = bool(
            pending_row is not None
            and str(pending_row.dispatch_id or "") == dispatch_id
        )
        has_review = is_current_proposal or any(
                str(review.dispatch_id or "") == dispatch_id
                and str(review.review_attempt_id or "") == dispatch_id
                and (str(review.id or "") == str(record.review_id or "")
                     or str(review.id or "").startswith(str(record.review_id or "") + ":"))
                and bool(record.review_id)
                and record_visible_for_state(review, state)
                and str(getattr(review, "origin", "") or "")
                != "proposal_rewrite"
                and review.review_status == "completed"
                and review.review_available
                and str(review.control_action or "") in {
                    "close_review", "request_changes",
                }
                for review in (getattr(state, "batch_reviews", None) or [])
            )
        if not has_review:
            terminal_gaps.append(dispatch_id)
    if terminal_gaps:
        missing.append(
            "terminal dispatches without a completed mandatory review: "
            + ", ".join(terminal_gaps[:8])
        )
    control = str(review.get("control_action") or "")
    if control and control != "close_review":
        missing.append("the last batch review is not a close")
    return ReadinessResult(
        ready=not missing,
        missing=missing,
        stage=stage,
        fingerprint=_fingerprint([plan_id, round_number, lineage, len(receipts)]),
    )


def _direction_mandate(state: Any) -> Any:
    pending = getattr(state.round_loop, "pending_execution_review", None)
    if (
        pending is not None
        and pending.mandate_captured
        and pending.plan_id == str(getattr(state.current_plan, "id", ""))
        and pending.round_number == state.current_round
    ):
        return pending.mandate_snapshot
    return state.research_mandate


def _provisional_fingerprint(state: Any, provisional_result: Any) -> str:
    round_number = int(getattr(state, "current_round", 0) or 0)
    lineage = _lineage(state)
    plan = getattr(state, "current_plan", None)
    stage = str(getattr(plan, "stage", "") or "full")
    plan_id = str(getattr(plan, "id", "") or "")
    scope = f"r{round_number}:{stage}"
    dispatch_ids = [
        record.dispatch_id
        for record in (
            getattr(state.round_loop, "additional_execution_dispatches", None) or []
        )
        if int(record.round_number or 0) == round_number
        and record_visible_for_state(record, state)
        and (
            str(record.plan_id or "") == plan_id
            or str(record.budget_scope or "") == scope
        )
    ]
    receipts = [
        {
            "id": str(getattr(item, "id", "") or ""),
            "status": str(getattr(item, "execution_status", "") or ""),
            "plan_id": str(getattr(item, "plan_id", None) or ""),
            "dispatch_id": str(getattr(item, "dispatch_id", None) or ""),
            "execution_purpose": str(
                getattr(item, "execution_purpose", "") or ""
            ),
            "design_observations": [
                observation.model_dump(mode="json")
                if hasattr(observation, "model_dump") else observation
                for observation in (
                    getattr(item, "design_observations", None) or []
                )
            ],
            "code": str(getattr(item, "code", "") or ""),
            "output": str(getattr(item, "output", "") or ""),
            "error": str(getattr(item, "error", "") or ""),
            "analysis_modalities": list(
                getattr(item, "analysis_modalities", None) or []
            ),
            "analysis_generation": int(
                getattr(item, "analysis_generation", 0) or 0
            ),
            "cohort_generation": int(
                getattr(item, "cohort_generation", 0) or 0
            ),
            "cohort_digest": getattr(item, "cohort_digest", None),
        }
        for item in (getattr(state, "code_history", None) or [])
        if int(getattr(item, "round_number", -1) or -1) == round_number
        and str(getattr(item, "lineage_id", None) or "main") == lineage
    ]
    mandate = _direction_mandate(state)
    mandate_payload = (
        mandate.model_dump(mode="json")
        if hasattr(mandate, "model_dump") else mandate
    )
    return _fingerprint({
        "round": round_number,
        "lineage": lineage,
        "plan_id": plan_id,
        "plan_stage": stage,
        "plan_approved_by": str(getattr(plan, "approved_by", None) or ""),
        "plan_body": str(getattr(plan, "body", "") or ""),
        "mandate": mandate_payload,
        "dispatch_ids": sorted(dispatch_ids),
        "receipts": receipts,
        "findings": list(getattr(provisional_result, "bioinformatics_findings", None) or []),
        "evidence": list(getattr(provisional_result, "evidence_execution_ids", None) or []),
        "round_status": str(getattr(provisional_result, "round_status", "") or ""),
        "technical_warnings": list(
            getattr(provisional_result, "technical_warnings", None) or []
        ),
    })


def _normalize_report(payload: Any) -> Any:
    from backend.models.schemas import ExplorationReport

    if payload is None:
        return None
    if isinstance(payload, ExplorationReport):
        return payload
    if isinstance(payload, dict):
        return ExplorationReport.from_llm_dict(payload)
    return payload


def _evidence_technical_unavailable(record: Dict[str, Any]) -> bool:
    status = str(record.get("assessment_status") or "").lower()
    if status == "unavailable":
        return True
    if str(record.get("status") or "").lower() in {"failed", "skipped", "partial"}:
        return bool(
            record.get("scheduler_limitation")
            or record.get("limitations")
            or record.get("timed_out")
            or record.get("assessment_limitations")
        )
    return False


async def prepare_direction_discovery(
    workflow: Any,
    state: Any,
    *,
    provisional_result: Any,
    graph_state: Any = None,
) -> ReadinessResult:
    """Call the existing candidate/literature/scoring owners before close leaves."""
    from backend.utils.direction_evidence import (
        build_fallback_direction_evidence,
    )

    plan = getattr(state, "current_plan", None)
    plan_id = str(getattr(plan, "id", "") or "")
    round_number = int(getattr(state, "current_round", 0) or 0)
    lineage = _lineage(state)
    fingerprint = _provisional_fingerprint(state, provisional_result)
    mandate = _direction_mandate(state)
    # External model owners see the same frozen policy without replacing live
    # state policy while an await permits user edits.
    model_state = state.model_copy(update={"research_mandate": mandate.model_copy(deep=True)})
    existing = getattr(state, "direction_discovery_readiness", None)
    if (
        existing is not None
        and existing.source_fingerprint == fingerprint
        and existing.status == "ready"
    ):
        # Ready preflight is durable for exactly these inputs.  This holds even
        # after synthesis consumed it: a reentry must not call candidate or
        # literature owners again, and synthesis owns the duplicate-close
        # refusal instead.
        return ReadinessResult(
            ready=True,
            assessed_empty=bool(existing.assessed_empty),
            prepared=existing,
            stage="stage2",
            fingerprint=fingerprint,
        )

    pi_agent = getattr(workflow, "pi_agent", None)
    literature_agent = getattr(workflow, "literature_agent", None)
    if pi_agent is None:
        raise RuntimeError("direction discovery requires the PI agent")
    missing: List[str] = []
    raw_candidates: List[Dict[str, Any]] = []
    direction_evidence: List[Dict[str, Any]] = []
    report = None
    technical_error: Optional[str] = None
    assessed_empty = False
    try:
        raw_candidates = list(
            await pi_agent.generate_raw_direction_candidates(
                model_state, provisional_result,
            ) or []
        )
    except (WorkflowTerminatedError, WorkflowSupersededError):
        raise
    except Exception as exc:
        technical_error = f"candidate generation failed: {exc}"
    generation_error = str(
        getattr(pi_agent, "last_candidate_generation_error", "") or ""
    )
    if generation_error:
        technical_error = technical_error or generation_error
    if not technical_error:
        if raw_candidates:
            literature_status = ""
            if isinstance(graph_state, dict):
                literature_result = graph_state.get("literature_result") or {}
                if isinstance(literature_result, dict):
                    literature_status = str(
                        literature_result.get("status") or ""
                    ).strip().lower()
            skipped_status = (
                literature_status
                if literature_status in {"skipped", "disabled", "unavailable"}
                else ""
            )
            if skipped_status:
                # An existing skipped/disabled literature stage is an
                # unavailable input, not authorization for a new model call.
                direction_evidence = [
                    item.model_dump(mode="json") if hasattr(item, "model_dump") else dict(item)
                    for item in build_fallback_direction_evidence(
                        raw_candidates,
                        status=skipped_status,
                        reason=(
                            "Literature research was "
                            f"{skipped_status} for this run; no new "
                            "direction-literature call was made."
                        ),
                        limitations=[
                            "PI-directed literature evidence is unavailable "
                            "because the literature stage did not run."
                        ],
                    )
                ]
            elif literature_agent is None:
                direction_evidence = [
                    item.model_dump(mode="json") if hasattr(item, "model_dump") else dict(item)
                    for item in build_fallback_direction_evidence(
                        raw_candidates,
                        status="failed",
                        reason="Literature agent is unavailable.",
                        limitations=["PI-directed literature evidence is unavailable."],
                    )
                ]
            else:
                try:
                    evidence = await literature_agent.evaluate_direction_literature_search(
                        raw_candidates,
                        state=model_state,
                        pi_plan_fn=pi_agent.plan_direction_literature_search,
                        pi_review_fn=pi_agent.review_direction_literature_search,
                        intervention_fn=getattr(workflow, "_wait_for_llm_intervention", None),
                        phase="exploration",
                    )
                    direction_evidence = [
                        item.model_dump(mode="json") if hasattr(item, "model_dump") else dict(item)
                        for item in evidence or []
                    ]
                except (WorkflowTerminatedError, WorkflowSupersededError):
                    raise
                except Exception as exc:
                    technical_error = f"direction literature evaluation failed: {exc}"
        if not technical_error:
            try:
                report = await pi_agent.score_directions_with_evidence(
                    model_state,
                    provisional_result,
                    raw_candidates,
                    direction_evidence,
                )
            except (WorkflowTerminatedError, WorkflowSupersededError):
                raise
            except Exception as exc:
                technical_error = f"direction scoring failed: {exc}"
    scoring_error = str(
        getattr(pi_agent, "last_candidate_scoring_error", "") or ""
    )
    if scoring_error:
        technical_error = technical_error or scoring_error
    report = _normalize_report(report)
    if not technical_error and not raw_candidates and report is not None:
        # The scoring owner may echo a candidate-shaped narrative even when the
        # candidate generator returned nothing.  An assessed-empty result cannot
        # introduce directions nobody proposed.
        report.research_direction_candidates = []
        report.raw_direction_candidates = []
        report.direction_literature_evidence = []
        report.direction_dependency_graph = {}
    if not technical_error:
        if not raw_candidates:
            assessed_empty = True
        else:
            evidence_by_direction = {
                str(item.get("direction_id") or ""): item
                for item in direction_evidence
                if isinstance(item, dict)
            }
            for candidate in (
                getattr(report, "research_direction_candidates", None) or []
            ):
                direction_id = str(candidate.get("direction_id") or "")
                if not str(candidate.get("data_support_summary") or "").strip():
                    missing.append(
                        f"candidate {direction_id or '?'} has no data-support summary"
                    )
                if not str(candidate.get("literature_support_summary") or "").strip():
                    missing.append(
                        f"candidate {direction_id or '?'} has no literature-support summary"
                    )
                evidence = evidence_by_direction.get(direction_id)
                if evidence is None:
                    missing.append(
                        f"candidate {direction_id or '?'} has no direction-literature evidence"
                    )
                    continue
                if (
                    str(evidence.get("assessment_status") or "unassessed")
                    == "unassessed"
                    and not _evidence_technical_unavailable(evidence)
                ):
                    missing.append(
                        f"candidate {direction_id or '?'} literature evidence is unassessed"
                    )
            if report is None:
                missing.append("direction scoring returned no report")

    status = "missing" if technical_error or missing else "ready"
    prepared = DirectionDiscoveryReadiness(
        round_number=round_number,
        lineage_id=lineage,
        plan_id=plan_id,
        status=status,
        assessed_empty=assessed_empty,
        missing=(missing[:40] + ([technical_error] if technical_error else []))[:40],
        raw_candidates=raw_candidates[:40],
        direction_literature_evidence=direction_evidence[:40],
        exploration_report=(
            report.model_dump(mode="json")
            if report is not None and hasattr(report, "model_dump") else None
        ),
        dispatch_id=next(
            (
                record.dispatch_id
                for record in reversed(
                    getattr(state.round_loop, "additional_execution_dispatches", None) or []
                )
                if int(record.round_number or 0) == round_number
                and record_visible_for_state(record, state)
                and (
                    str(record.plan_id or "") == plan_id
                    or str(record.budget_scope or "")
                    == f"r{round_number}:{str(getattr(plan, 'stage', '') or 'full')}"
                )
            ),
            None,
        ),
        source_fingerprint=fingerprint,
        policy_identity={
            "phase": "exploration",
            "plan_id": plan_id,
            "plan_stage": str(getattr(plan, "stage", "") or "full"),
            "plan_approved_by": str(
                getattr(plan, "approved_by", None) or ""
            ),
            "lineage_id": lineage,
            "mandate_version": int(
                getattr(mandate, "version", 0)
                or 0
            ),
            "mandate": (
                mandate.model_dump(mode="json")
                if hasattr(mandate, "model_dump")
                else None
            ),
        },
        technical_error=technical_error,
    )
    state.direction_discovery_readiness = prepared
    return ReadinessResult(
        ready=prepared.status == "ready",
        missing=list(prepared.missing),
        assessed_empty=assessed_empty,
        prepared=prepared,
        stage="stage2",
        fingerprint=fingerprint,
    )


def _required_direction_keys(state: Any, directions_with_results: Any) -> List[str]:
    from backend.workflow.direction_coverage import normalize_direction_key

    keys: List[str] = []
    if isinstance(directions_with_results, dict):
        keys = [
            normalize_direction_key(str(key))
            for key in directions_with_results if str(key)
        ]
    if not keys:
        try:
            from backend.workflow.direction_coverage import selected_direction_keys

            keys = sorted(str(key) for key in selected_direction_keys(state))
        except Exception:
            keys = []
    for item in getattr(state, "active_direction_batch", None) or []:
        if not isinstance(item, dict):
            continue
        key = normalize_direction_key(
            str(item.get("direction_key") or item.get("direction") or "")
        )
        if key and key not in keys:
            keys.append(key)
    return keys


def assess_integration_readiness(
    state: Any,
    directions_with_results: Any,
) -> ReadinessResult:
    """Compare required direction scope with persisted results before synthesis."""
    required = _required_direction_keys(state, directions_with_results)
    available = set()
    partial = set()
    if isinstance(directions_with_results, dict):
        for key, result in directions_with_results.items():
            if result is None:
                continue
            available.add(str(key))
            if str(getattr(result, "round_status", "") or "") == "partial":
                partial.add(str(key))
    elif isinstance(directions_with_results, (list, tuple)):
        # The integration owner consumes the list-shaped projection built by
        # ``_build_directions_with_results_for_correlation``.  A persisted
        # result is available even when partial; only not-attempted directions
        # are missing.
        from backend.workflow.direction_coverage import normalize_direction_key

        for item in directions_with_results:
            if not isinstance(item, dict):
                continue
            key = normalize_direction_key(
                str(item.get("direction_key") or item.get("direction") or "")
            )
            if not key:
                continue
            if item.get("round_number") is None:
                continue
            status = str(item.get("round_status") or "")
            if not status or status == "not_attempted":
                continue
            available.add(key)
            if status in {"partial", "completed_with_fallback"}:
                partial.add(key)
    from backend.workflow.direction_coverage import normalize_direction_key

    waivers = {
        normalize_direction_key(str(item))
        for item in (
            (getattr(state, "sandbox_state", None) or {}).get(
                "integration_scope_waivers", []
            ) or []
        )
        if str(item)
    }
    missing = [
        key for key in required
        if key not in available and key not in waivers
    ]
    fingerprint = _fingerprint({
        "required": required,
        "available": sorted(available),
        "partial": sorted(partial),
        "waivers": sorted(waivers),
        "mandate_version": int(
            getattr(getattr(state, "research_mandate", None), "version", 0) or 0
        ),
    })
    return ReadinessResult(
        ready=not missing,
        missing=missing[:40],
        prepared={
            "required": required,
            "available": sorted(available),
            "partial": sorted(partial),
            "waivers": sorted(waivers),
            "missing": missing[:40],
            "input_fingerprint": fingerprint,
        },
        stage="integration",
        fingerprint=fingerprint,
    )
