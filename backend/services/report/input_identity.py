"""Stable identity of the material inputs to a detailed report draft.

The fingerprint covers the data a staged/detailed report actually reads: round
results (including a saved ``report_chapter`` reused by detailed rendering),
code/analysis receipts and logs, plans and declarations, artifacts with their
prose, visible reviews and gate decisions.  Only state this report generator
itself writes (segment ownership/supplement bookkeeping) is excluded.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any


def _digest(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _iso(value: Any) -> str:
    if hasattr(value, "isoformat"):
        try:
            return value.isoformat()
        except Exception:
            pass
    return str(value or "")


def _code_receipt(record: Any) -> dict[str, Any]:
    return {
        "id": str(getattr(record, "id", "") or ""),
        "code": str(getattr(record, "code", "") or ""),
        "output": str(getattr(record, "output", "") or ""),
        "error": str(getattr(record, "error", "") or ""),
        "round_number": int(getattr(record, "round_number", 0) or 0),
        "analysis_modalities": list(
            getattr(record, "analysis_modalities", None) or []
        ),
        "plan_id": getattr(record, "plan_id", None),
        "dispatch_id": getattr(record, "dispatch_id", None),
        "plan_step_ids": list(getattr(record, "plan_step_ids", None) or []),
        "execution_purpose": str(
            getattr(record, "execution_purpose", "") or ""
        ),
        "execution_status": str(
            getattr(record, "execution_status", "") or ""
        ),
        "lineage_id": str(getattr(record, "lineage_id", "") or "main"),
        "analysis_generation": int(
            getattr(record, "analysis_generation", 0) or 0
        ),
        "cohort_generation": int(
            getattr(record, "cohort_generation", 0) or 0
        ),
        "cohort_digest": getattr(record, "cohort_digest", None),
        "design_observations": [
            item.model_dump(mode="json")
            if hasattr(item, "model_dump") else item
            for item in (getattr(record, "design_observations", None) or [])
        ],
        "timestamp": _iso(getattr(record, "timestamp", None)),
    }


def _analysis_step(record: Any) -> dict[str, Any]:
    return {
        "id": str(getattr(record, "id", "") or ""),
        "step_number": int(getattr(record, "step_number", 0) or 0),
        "step_type": str(getattr(record, "step_type", "") or ""),
        "code": str(getattr(record, "code", "") or ""),
        "code_output": str(getattr(record, "code_output", "") or ""),
        "code_error": str(getattr(record, "code_error", "") or ""),
        "code_description": str(getattr(record, "code_description", "") or ""),
        "plan_id": getattr(record, "plan_id", None),
        "dispatch_id": getattr(record, "dispatch_id", None),
        "plan_step_ids": list(getattr(record, "plan_step_ids", None) or []),
        "execution_id": getattr(record, "execution_id", None),
        "saved_figure_filenames": list(
            getattr(record, "saved_figure_filenames", None) or []
        ),
        "findings": list(getattr(record, "findings", None) or []),
        "finding_records": list(getattr(record, "finding_records", None) or []),
        "evidence_execution_ids": list(
            getattr(record, "evidence_execution_ids", None) or []
        ),
        "annotation_result_summary": getattr(
            record, "annotation_result_summary", None,
        ),
        "timestamp": _iso(getattr(record, "timestamp", None)),
    }


def report_input_fingerprint(state: Any, lineage_id: str, *, notebook_cells: Any = None) -> str:
    """Hash actual report inputs, excluding state versions and own outputs."""
    from backend.services.lineage_visibility import (
        current_lineage_id, inherited_round_keys, record_visible_for_state,
    )
    from backend.services.review_history import iter_review_history

    target = str(lineage_id or "main")
    current = current_lineage_id(state)
    exact_scope = target == current
    inherited_keys = inherited_round_keys(state) if exact_scope else set()

    rounds = []
    for result in getattr(state, "round_results", None) or []:
        if str(getattr(result, "lineage_id", None) or "main") != target:
            continue
        payload = result.model_dump(mode="json")
        # Segment/supplement ownership is written by this generator; the saved
        # round chapter is a material input reused by detailed rendering.
        for generated in ("report_segment_id", "report_supplement_ids"):
            payload.pop(generated, None)
        rounds.append(payload)

    visible_dispatches = {
        str(getattr(record, "dispatch_id", "") or "")
        for record in (
            getattr(getattr(state, "round_loop", None),
                    "additional_execution_dispatches", None) or []
        )
        if exact_scope and record_visible_for_state(record, state)
    }
    visible_rounds = {
        int(getattr(result, "round_number", 0) or 0)
        for result in (getattr(state, "round_results", None) or [])
        if str(getattr(result, "lineage_id", None) or "main") == target
    }
    visible_rounds.update(round_number for _source, round_number in inherited_keys)

    reviews = iter_review_history(state, lineage_id=target)

    decisions = []
    for record in getattr(state, "gate_decision_records", None) or []:
        if exact_scope and not record_visible_for_state(record, state):
            continue
        if not exact_scope and str(getattr(record, "lineage_id", None) or "main") != target:
            continue
        dispatch_id = str(getattr(record, "dispatch_id", None) or "")
        if dispatch_id:
            if exact_scope and dispatch_id not in visible_dispatches:
                continue
        elif int(getattr(record, "round_number", 0) or 0) not in visible_rounds:
            # A decision without a dispatch id is still source-scoped by its
            # exact visible round; never blanket-include every inherited gate.
            continue
        decisions.append({
            "id": str(getattr(record, "id", "") or ""),
            "gate": str(getattr(record, "gate", "") or ""),
            "round_number": int(getattr(record, "round_number", 0) or 0),
            "stage": str(getattr(record, "stage", "") or ""),
            "actor": str(getattr(record, "actor", "") or ""),
            "action": dict(getattr(record, "action", None) or {}),
            "rationale": str(getattr(record, "rationale", "") or ""),
            "dispatch_id": getattr(record, "dispatch_id", None),
            "mandate_version": getattr(record, "mandate_version", None),
        })

    plans = []
    for plan in [
        getattr(state, "current_plan", None),
        *(getattr(state, "plan_versions", None) or []),
    ]:
        if plan is None:
            continue
        branch = str(getattr(plan, "branch_id", None) or "main")
        plan_round = int(getattr(plan, "round_number", 0) or 0)
        if exact_scope and not record_visible_for_state(plan, state):
            continue
        if not exact_scope and branch != target:
            continue
        plans.append({
            "id": str(getattr(plan, "id", "") or ""),
            "phase": str(getattr(plan, "phase", "") or ""),
            "stage": str(getattr(plan, "stage", "") or ""),
            "status": str(getattr(plan, "status", "") or ""),
            "body": str(getattr(plan, "body", "") or ""),
            "steps": [
                step.model_dump(mode="json")
                if hasattr(step, "model_dump") else step
                for step in (getattr(plan, "steps", None) or [])
            ],
            "revision_of": getattr(plan, "revision_of", None),
            "change_explanation": getattr(plan, "change_explanation", None),
            "revision_reason": getattr(plan, "revision_reason", None),
            "cohort_declaration_id": getattr(
                plan, "cohort_declaration_id", None,
            ),
            "cohort_declaration_draft": getattr(
                plan, "cohort_declaration_draft", None,
            ),
            "scope_contract_version": getattr(
                plan, "scope_contract_version", None,
            ),
            "foundation_inventory_id": getattr(
                plan, "foundation_inventory_id", None,
            ),
            "round_number": plan_round,
            "branch_id": branch,
        })

    artifacts = []
    for record in [
        *(getattr(state, "publication_figures", None) or []),
        *(getattr(state, "publication_tables", None) or []),
    ]:
        if exact_scope:
            if not record_visible_for_state(record, state):
                continue
        elif str(getattr(record, "lineage_id", None) or "main") != target:
            continue
        artifacts.append({
            "id": str(getattr(record, "id", "") or ""),
            "name": str(getattr(record, "name", "") or ""),
            "description": str(getattr(record, "description", "") or ""),
            "interpretation": str(
                getattr(record, "interpretation", "") or ""
            ),
            "analysis_metadata": dict(
                getattr(record, "analysis_metadata", None) or {}
            ),
            "sha256": str(
                getattr(record, "render_sha256", None)
                or getattr(record, "csv_sha256", None)
                or ""
            ),
            "pdf_sha256": str(getattr(record, "pdf_sha256", None) or ""),
            "source_execution_id": getattr(record, "source_execution_id", None),
            "plan_id": getattr(record, "plan_id", None),
            "dispatch_id": getattr(record, "dispatch_id", None),
            "round": int(getattr(record, "round_number", 0) or 0),
            "cohort_generation": int(
                getattr(record, "cohort_generation", 0) or 0
            ),
            "cohort_digest": getattr(record, "cohort_digest", None),
            "pi_feedback": getattr(record, "pi_feedback", None),
            "is_current": bool(getattr(record, "is_current", True)),
            "is_publication": bool(getattr(record, "is_publication", True)),
            "producer_status": str(
                getattr(record, "producer_status", "published") or ""
            ),
            "review_status": str(
                getattr(getattr(record, "review_status", ""), "value", None)
                or getattr(record, "review_status", "")
                or ""
            ),
        })

    def _step_visible(record: Any) -> bool:
        if not exact_scope:
            return True
        dispatch_id = str(getattr(record, "dispatch_id", None) or "")
        if dispatch_id:
            return dispatch_id in visible_dispatches
        plan_id = str(getattr(record, "plan_id", None) or "")
        if plan_id:
            return any(plan["id"] == plan_id for plan in plans)
        return True

    code_history = [
        _code_receipt(record)
        for record in (getattr(state, "code_history", None) or [])
        if (
            str(getattr(record, "lineage_id", None) or "main") == target
            and _step_visible(record)
        )
    ]
    analysis_log = [
        _analysis_step(record)
        for record in (getattr(state, "analysis_log", None) or [])
        if _step_visible(record)
    ]

    # These retained inputs appear in the review/planning prompts or saved
    # report sections. They exclude transient status and generated report paths.
    material = state.model_dump(mode="json", include={
        "name", "initial_instruction", "final_summary", "treatment_groups",
        "data_files", "biochemistry_indicators", "annotation_state",
        "annotation_record", "exploration_report", "user_chosen_directions",
        "user_chosen_direction", "direction_selection_records", "score_definitions",
        "method_decisions", "bulk_input_profiles", "chat_analysis_reviews",
        "literature_reports", "human_messages", "legacy_artifacts",
        "invalidated_artifact_stems", "artifact_registry_version",
    })
    visible_plan_ids = {plan["id"] for plan in plans}
    material["cohort_declarations"] = [
        declaration.model_dump(mode="json")
        for declaration in state.cohort_declarations
        if declaration.plan_id in visible_plan_ids
    ]
    kept_claims = [
        claim for claim in (getattr(state, "claims", None) or [])
        if (
            record_visible_for_state(claim, state)
            if exact_scope
            else str(getattr(claim, "lineage_id", "main") or "main") == target
        )
    ]
    kept_claim_ids = {str(claim.id) for claim in kept_claims}
    material["claims"] = [
        claim.model_dump(mode="json") for claim in kept_claims
    ]
    material["evidence_links"] = [
        link.model_dump(mode="json")
        for link in (getattr(state, "evidence_links", None) or [])
        if str(link.claim_id) in kept_claim_ids
    ]
    material["claim_relations"] = [
        relation.model_dump(mode="json")
        for relation in (getattr(state, "claim_relations", None) or [])
        if str(relation.from_claim) in kept_claim_ids
        and str(relation.to_claim) in kept_claim_ids
    ]
    kept_links = [
        link for link in (getattr(state, "evidence_links", None) or [])
        if str(link.claim_id) in kept_claim_ids
        and isinstance(getattr(link, "ref", None), dict)
    ]
    kept_reference_ids = {
        str(link.ref.get("reference_id"))
        for link in kept_links
        if str(link.ref.get("reference_id") or "")
    }
    kept_consultation_ids = {
        str(link.ref.get("consultation_id"))
        for link in kept_links
        if str(link.ref.get("consultation_id") or "")
    }
    kept_pmids = {
        str(link.ref.get("pmid"))
        for link in kept_links
        if str(link.ref.get("pmid") or "")
    }
    kept_reference_ids.update(
        str(reference.id)
        for reference in (getattr(state, "literature_references", None) or [])
        if str(getattr(reference, "pmid", "") or "") in kept_pmids
        and (not exact_scope or record_visible_for_state(reference, state))
    )
    material["literature_references"] = [
        reference.model_dump(mode="json")
        for reference in (getattr(state, "literature_references", None) or [])
        if (
            str(reference.id) in kept_reference_ids
            or str(getattr(reference, "pmid", "") or "") in kept_pmids
        )
        and (not exact_scope or record_visible_for_state(reference, state))
    ]
    material["literature_consultations"] = [
        row.model_dump(mode="json")
        for row in (getattr(state, "literature_consultations", None) or [])
        if (
            str(row.id) in kept_consultation_ids
            or (
                exact_scope
                and str(getattr(row, "lineage_id", "main") or "main") == target
            )
        )
        and (not exact_scope or record_visible_for_state(row, state))
    ]
    material["literature_reports"] = [
        report.model_dump(mode="json")
        for report in (getattr(state, "literature_reports", None) or [])
        if (
            str(getattr(report, "lineage_id", None) or "main") == target
            if getattr(report, "lineage_id", None) is not None
            else target == "main"
        )
        and (not exact_scope or record_visible_for_state(report, state))
    ]
    from backend.services.independent_review import report_material

    return _digest({
        "material": material,
        "phase4": report_material(state, target),
        "notebook_cells": notebook_cells,
        "lineage_id": target,
        "rounds": rounds,
        "code_history": code_history,
        "analysis_log": analysis_log,
        "reviews": reviews,
        "decisions": decisions,
        "plans": plans,
        "artifacts": artifacts,
    })
