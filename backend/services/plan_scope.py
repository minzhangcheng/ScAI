"""Durable foundation identity and Innovation plan-scope contracts.

This module records only Host-observed plan, execution, checkpoint, and cohort
identity. It deliberately does not infer scientific overlap from method text.
"""
from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Iterable, Optional

from backend.models.schema_parts.session import (
    AcceptedFoundationInventory,
    AcceptedFoundationStep,
    AnalysisPlan,
    FoundationReference,
)
from backend.services.cohort_identity import active_cohort_identity
from backend.services.execution_evidence import (
    PLAN_LINKED_RECEIPT_STATUSES,
    execution_is_current_receipt,
)
from backend.services.figure_contract import collect_plan_figure_requirements


logger = logging.getLogger(__name__)

SCOPE_CONTRACT_VERSION = 1
_MAX_INVENTORIES = 8
_MAX_STEP_RECEIPTS = 64
_MAX_FOUNDATION_REFERENCES = 16
# Scope correction is a Host-owned repair of technical identity fields. It is
# deliberately independent of the executor revision budget and may run once per
# (lineage, round, stage, logical task) context.
MAX_PLAN_SCOPE_CORRECTION_ATTEMPTS = 1


class FoundationInventoryError(ValueError):
    """A Round 1 foundation cannot be identified from durable Host records."""


class PlanScopeValidationError(ValueError):
    """A plan's structured scope references violate the technical contract."""


class PlanScopeStatus(str, Enum):
    """Typed outcome of one scope check, never inferred from prose."""

    VALID = "valid"
    SCOPE_CORRECTABLE = "scope_correctable"
    EVIDENCE_MISSING = "evidence_missing"
    INVALID = "invalid"


@dataclass
class PlanScopeValidationResult:
    """One typed scope decision shared by approval and finalization.

    ``missing`` and ``available_sources`` are populated from Host records, not
    from model output, so a caller can wait for real evidence instead of asking
    a model to guess it.
    """

    status: PlanScopeStatus
    errors: list[str] = field(default_factory=list)
    error_codes: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    available_sources: list[str] = field(default_factory=list)
    inventory: Optional[AcceptedFoundationInventory] = None
    detail: str = ""
    corrected: bool = False
    corrected_by: Optional[str] = None
    recovered: bool = False

    @property
    def valid(self) -> bool:
        return self.status is PlanScopeStatus.VALID

    @property
    def executable(self) -> bool:
        """The plan may proceed to execution."""
        return self.valid

    @property
    def scope_correctable(self) -> bool:
        return self.status is PlanScopeStatus.SCOPE_CORRECTABLE

    @property
    def evidence_missing(self) -> bool:
        return self.status is PlanScopeStatus.EVIDENCE_MISSING

    @property
    def next_action(self) -> str:
        if self.valid:
            return "execute"
        if self.status is PlanScopeStatus.SCOPE_CORRECTABLE:
            return "correct_scope"
        if self.status is PlanScopeStatus.EVIDENCE_MISSING:
            return "wait_for_input"
        return "revise_plan"

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status.value,
            "errors": list(self.errors),
            "error_codes": list(self.error_codes),
            "missing": list(self.missing),
            "available_sources": list(self.available_sources),
            "inventory_id": (
                self.inventory.inventory_id
                if self.inventory is not None else None
            ),
            "detail": self.detail,
            "corrected": bool(self.corrected),
            "corrected_by": self.corrected_by,
            "recovered": bool(self.recovered),
            "executable": self.executable,
            "scope_correctable": self.scope_correctable,
            "evidence_missing": self.evidence_missing,
            "next_action": self.next_action,
        }


def current_lineage_id(state: Any) -> str:
    return str(getattr(state, "restore_branch_id", None) or "main")


def is_innovation_scope(
    state: Any,
    plan: Any = None,
    *,
    phase: Optional[str] = None,
    planning_stage: Optional[str] = None,
) -> bool:
    stage = str(
        planning_stage or getattr(plan, "stage", None) or ""
    ).lower()
    if stage == "stage2":
        # Stage 1 end_analysis can continue into Stage 2 in the same round;
        # foundation reuse is required even though current_round is still 1.
        return True
    phase = str(
        phase
        or getattr(plan, "phase", None)
        or getattr(getattr(state, "analysis_phase", None), "value", "")
        or ""
    ).lower()
    return phase == "innovation" or int(
        getattr(state, "current_round", 0) or 0
    ) > 1


def _inventory_identity(lineage_id: str, plan_id: str, checkpoint_id: str) -> str:
    payload = "\0".join((lineage_id, plan_id, checkpoint_id)).encode("utf-8")
    return "foundation-v1-" + hashlib.sha256(payload).hexdigest()[:40]


def _valid_foundation_receipts(
    state: Any,
    *,
    round_number: int,
    plan_id: str,
    lineage_id: str,
) -> dict[int, list[str]]:
    result: dict[int, list[str]] = {}
    for receipt in getattr(state, "code_history", None) or []:
        if getattr(receipt, "executor_run_kind", None) != "ordinary":
            continue
        if (
            getattr(receipt, "plan_binding_status", None)
            not in PLAN_LINKED_RECEIPT_STATUSES
        ):
            continue
        if not execution_is_current_receipt(
            receipt,
            round_number=round_number,
            plan_id=plan_id,
            lineage_id=lineage_id,
        ):
            continue
        for raw_step_id in getattr(receipt, "plan_step_ids", None) or []:
            try:
                step_id = int(raw_step_id)
            except (TypeError, ValueError):
                continue
            if step_id <= 0:
                continue
            result.setdefault(step_id, []).append(str(receipt.id))
    return {
        step_id: list(dict.fromkeys(ids))[:_MAX_STEP_RECEIPTS]
        for step_id, ids in result.items()
    }


def _plan_effective_round(plan: Any, *, round_hint: Any = None) -> int:
    plan_round = int(getattr(plan, "round_number", 0) or 0)
    if plan_round:
        return plan_round
    try:
        return int(round_hint or 0)
    except (TypeError, ValueError):
        return 0


def _accepted_round1_foundation_plan(
    state: Any,
    lineage_id: str,
) -> Optional[AnalysisPlan]:
    """Return the one accepted Round 1 plan that owns the foundation.

    Text plans carry no step ids, so the receipt selector must identify the
    exact accepted version. Falling back to any version that happens to have
    receipts would bind a superseded revision to the current foundation.
    """
    candidates: list[AnalysisPlan] = []
    seen: set[str] = set()
    retained_round1_ids: set[str] = set()

    def add(raw: Any, *, round_hint: Any = None) -> None:
        if raw is None:
            return
        try:
            if hasattr(raw, "model_dump"):
                plan = AnalysisPlan.model_validate(raw.model_dump(mode="python"))
            elif isinstance(raw, dict):
                plan = AnalysisPlan.model_validate(raw)
            else:
                return
        except Exception:
            return
        plan_id = str(getattr(plan, "id", "") or "")
        if not plan_id:
            return
        effective_round = _plan_effective_round(plan, round_hint=round_hint)
        if effective_round in (0, 1):
            retained_round1_ids.add(plan_id)
        if effective_round not in (0, 1) or plan_id in seen:
            return
        seen.add(plan_id)
        candidates.append(plan)

    current = getattr(state, "current_plan", None)
    if current is not None and str(
        getattr(current, "status", "") or ""
    ) in {"approved", "executing", "completed"}:
        add(current)
    for entry in getattr(state, "plan_versions", None) or []:
        add(entry)

    # Old sessions retained only the approved plan in dialogue history. Use
    # that source only when neither current_plan nor plan_versions records any
    # Round 1 plan at all (including another branch's plan).
    if not retained_round1_ids:
        for entry in reversed(getattr(state, "plan_dialogue_history", None) or []):
            if not isinstance(entry, dict) or entry.get("pi_decision") != "approved":
                continue
            add(entry.get("plan"), round_hint=entry.get("round"))

    candidates = [
        plan
        for plan in candidates
        if (str(getattr(plan, "branch_id", None) or "main") == lineage_id)
    ]
    superseded = {
        str(getattr(plan, "revision_of", "") or "")
        for plan in candidates
        if str(getattr(plan, "revision_of", "") or "")
    }
    candidates = [
        plan for plan in candidates
        if str(getattr(plan, "id", "") or "") not in superseded
    ]
    for stage in ("stage1", "full"):
        staged = [
            plan for plan in candidates
            if str(getattr(plan, "stage", "") or "") == stage
        ]
        if not staged:
            continue
        if len(staged) > 1:
            logger.warning(
                "Multiple accepted Round 1 %s plans exist for lineage %s; "
                "foundation evidence stays pending instead of guessing",
                stage,
                lineage_id,
            )
            return None
        return staged[0]
    return None


def _eligible_foundation_receipts(
    state: Any,
    *,
    plan_id: str,
    round_number: int,
    lineage_id: str,
    restrict_to: Optional[Iterable[str]] = None,
) -> list[str]:
    """Return every receipt that may evidence this exact plan's foundation.

    The selector is shared by capture and both reconstruction paths so a
    checkpoint can never widen the set it was captured with. The complete set
    is returned untruncated; bounding happens when an inventory is written.
    """
    allowed = (
        {str(value) for value in restrict_to if str(value or "")}
        if restrict_to is not None else None
    )
    receipts: list[str] = []
    for receipt in getattr(state, "code_history", None) or []:
        receipt_id = str(getattr(receipt, "id", "") or "")
        if not receipt_id:
            continue
        if allowed is not None and receipt_id not in allowed:
            continue
        if str(getattr(receipt, "executor_run_kind", "") or "") != "ordinary":
            continue
        if str(getattr(receipt, "execution_purpose", "") or "") == "supplementary":
            continue
        if str(getattr(receipt, "plan_binding_status", "") or "") == "supplementary":
            continue
        if getattr(receipt, "error", None):
            continue
        if not execution_is_current_receipt(
            receipt,
            round_number=round_number,
            plan_id=plan_id,
            lineage_id=lineage_id,
        ):
            continue
        receipts.append(receipt_id)
    return list(dict.fromkeys(receipts))


def _receipt_supports_plan_level_bulk(state: Any, receipt: Any) -> bool:
    modalities = {
        str(value)
        for value in (getattr(receipt, "analysis_modalities", None) or [])
        if str(value)
    }
    if "bulk_rna_seq" in modalities:
        return True
    profile_ids = {
        str(value)
        for value in (getattr(receipt, "input_profile_ids", None) or [])
        if str(value)
    }
    known_profiles = {
        str(getattr(profile, "id", "") or "")
        for profile in (getattr(state, "bulk_input_profiles", None) or [])
    }
    return bool(profile_ids & known_profiles)


def _plan_level_bulk_support(
    state: Any,
    execution_ids: Iterable[str],
) -> bool:
    """Whether the complete plan-level receipt set supports a bulk foundation."""
    by_id = {
        str(getattr(receipt, "id", "") or ""): receipt
        for receipt in (getattr(state, "code_history", None) or [])
    }
    selected = [
        by_id[str(execution_id)]
        for execution_id in execution_ids
        if str(execution_id) in by_id
    ]
    if not selected:
        return False
    has_bulk = False
    for receipt in selected:
        modalities = {
            str(value)
            for value in (getattr(receipt, "analysis_modalities", None) or [])
            if str(value)
        }
        if "single_cell" in modalities:
            return False
        if _receipt_supports_plan_level_bulk(state, receipt):
            has_bulk = True
    return has_bulk


def _bounded_plan_level_execution_ids(
    state: Any,
    execution_ids: Iterable[str],
) -> list[str]:
    """Bound an inventory's plan-level ids while retaining bulk evidence."""
    ids = list(dict.fromkeys(
        str(execution_id)
        for execution_id in execution_ids
        if str(execution_id or "").strip()
    ))
    if len(ids) <= 512:
        return ids
    by_id = {
        str(getattr(receipt, "id", "") or ""): receipt
        for receipt in (getattr(state, "code_history", None) or [])
    }
    bulk_ids = [
        execution_id for execution_id in ids
        if execution_id in by_id
        and _receipt_supports_plan_level_bulk(state, by_id[execution_id])
    ]
    bulk_set = set(bulk_ids)
    remainder = [
        execution_id for execution_id in ids if execution_id not in bulk_set
    ]
    return (bulk_ids + remainder)[:512]


def _figure_keys_by_step(plan: Any) -> dict[int, list[str]]:
    result: dict[int, list[str]] = {}
    try:
        requirements = collect_plan_figure_requirements(plan)
    except Exception:
        requirements = []
    for requirement in requirements:
        step_id = getattr(requirement, "plan_step_id", None)
        if step_id is None:
            continue
        result.setdefault(int(step_id), []).append(str(requirement.key))
    return {
        step_id: list(dict.fromkeys(keys))[:64]
        for step_id, keys in result.items()
    }


def _has_single_cell_foundation_evidence(state: Any, lineage_id: str) -> bool:
    for item in getattr(state, "data_files", None) or []:
        if str(getattr(item, "section", "") or "") != "sequencing":
            continue
        if str(getattr(item, "data_type", "") or "") in {"scRNA-seq", "loom"}:
            return True
    for receipt in getattr(state, "code_history", None) or []:
        modalities = {
            str(value)
            for value in (getattr(receipt, "analysis_modalities", None) or [])
            if str(value)
        }
        if "single_cell" not in modalities:
            continue
        if execution_is_current_receipt(receipt, lineage_id=lineage_id):
            return True
    return False


def _foundation_checkpoint_exists(
    state: Any,
    *,
    lineage_id: str,
    plan_id: str,
) -> bool:
    for checkpoint in getattr(state, "adata_checkpoints", None) or []:
        if str(getattr(checkpoint, "status", "") or "") != "available":
            continue
        if int(getattr(checkpoint, "round_number", 0) or 0) != 1:
            continue
        if str(getattr(checkpoint, "boundary", "") or "") not in {
            "stage1_complete", "round_complete",
        }:
            continue
        if (
            str(getattr(checkpoint, "session_lineage_id", None) or "main")
            != lineage_id
        ):
            continue
        if str(getattr(checkpoint, "source_plan_id", "") or "") != plan_id:
            continue
        return True
    return False


def foundation_decision_candidate(state: Any) -> Optional[dict[str, Any]]:
    """Read-only candidate for the human no-checkpoint foundation decision."""
    lineage_id = current_lineage_id(state)
    if not _has_single_cell_foundation_evidence(state, lineage_id):
        return None
    plan = _accepted_round1_foundation_plan(state, lineage_id)
    if plan is None:
        return None
    plan_id = str(getattr(plan, "id", "") or "")
    if not plan_id:
        return None
    receipt_ids = _eligible_foundation_receipts(
        state,
        plan_id=plan_id,
        round_number=1,
        lineage_id=lineage_id,
    )
    if not receipt_ids:
        return None
    if _foundation_checkpoint_exists(
        state, lineage_id=lineage_id, plan_id=plan_id,
    ):
        return None
    if resolve_foundation_inventory(state, reconstruct=True) is not None:
        return None

    history = list(getattr(state, "code_history", None) or [])
    last_index = -1
    receipt_set = set(receipt_ids)
    for index, receipt in enumerate(history):
        if str(getattr(receipt, "id", "") or "") in receipt_set:
            last_index = index
    later_execution_count = (
        max(len(history) - last_index - 1, 0) if last_index >= 0 else 0
    )
    last_capture_disclosure = ""
    failed = [
        record
        for record in (getattr(state, "adata_checkpoints", None) or [])
        if str(getattr(record, "status", "") or "") != "available"
        and str(getattr(record, "source_plan_id", "") or "") == plan_id
        and (
            str(getattr(record, "session_lineage_id", None) or "main")
            == lineage_id
        )
    ]
    if failed:
        failed.sort(
            key=lambda item: getattr(item, "created_at", datetime.min),
            reverse=True,
        )
        last_capture_disclosure = str(
            getattr(failed[0], "error_summary", None)
            or getattr(failed[0], "unavailable_reason", None)
            or ""
        )
    return {
        "plan_id": plan_id,
        "stage": str(getattr(plan, "stage", "") or "full"),
        "lineage_id": lineage_id,
        "receipt_ids": list(receipt_ids),
        "later_execution_count": later_execution_count,
        "last_capture_disclosure": last_capture_disclosure,
    }


def accept_receipts_only_foundation(
    state: Any,
    candidate: dict[str, Any],
    *,
    decision_id: str,
    decided_round: int,
    decided_stage: str,
) -> AcceptedFoundationInventory:
    """Persist the user's decision to continue without a checkpoint."""
    lineage_id = str(candidate.get("lineage_id") or "main")
    plan_id = str(candidate.get("plan_id") or "")
    decided_at = datetime.now().isoformat()
    disclosure = {
        "decision_id": str(decision_id),
        "decided_by": "user",
        "decided_at": decided_at,
        "decided_round": int(decided_round or 0),
        "decided_stage": str(decided_stage or "full"),
        "later_execution_count": int(
            candidate.get("later_execution_count") or 0
        ),
        "capture_disclosure": str(
            candidate.get("last_capture_disclosure") or ""
        ),
        "note": (
            "Round 1 had no AnnData checkpoint; the user chose to continue "
            "from execution receipts. Later steps reuse the live kernel object "
            "and cannot restore the Round 1 state from a checkpoint."
        ),
    }
    inventory = AcceptedFoundationInventory(
        inventory_id=_inventory_identity(lineage_id, plan_id, "receipts-only"),
        round_number=1,
        plan_id=plan_id,
        planning_stage=str(candidate.get("stage") or "full"),
        lineage_id=lineage_id,
        provenance="receipts_only",
        foundation_mode="receipts_only",
        foundation_disclosure=disclosure,
        adata_checkpoint_id=None,
        steps=[],
        evidence_execution_ids=_bounded_plan_level_execution_ids(
            state, candidate.get("receipt_ids") or [],
        ),
        observed_adata_structure={},
        accepted_at=datetime.now(),
    )
    inventories = list(getattr(state, "accepted_foundation_inventories", None) or [])
    inventories = [
        existing for existing in inventories
        if str(getattr(existing, "inventory_id", "")) != inventory.inventory_id
    ]
    state.accepted_foundation_inventories = (
        inventories + [inventory]
    )[-_MAX_INVENTORIES:]
    return inventory


def capture_accepted_foundation_inventory(
    state: Any,
    plan: Any,
    checkpoint: Any,
    *,
    provenance: str = "captured",
    plan_level_execution_ids: Optional[list[str]] = None,
) -> AcceptedFoundationInventory:
    """Create an idempotent Round 1 inventory from a successful checkpoint.

    No kernel query is performed. In particular, unavailable AnnData structure
    fields remain empty instead of being inferred from scientific code or prose.
    """
    if plan is None or int(getattr(plan, "round_number", 0) or 0) not in (0, 1):
        raise FoundationInventoryError("Round 1 plan identity is unavailable")
    checkpoint_status = str(getattr(checkpoint, "status", "") or "")
    if checkpoint is None or checkpoint_status != "available":
        raise FoundationInventoryError(
            "No available canonical AnnData checkpoint identifies the accepted foundation"
        )
    checkpoint_id = str(getattr(checkpoint, "checkpoint_id", "") or "")
    plan_id = str(getattr(plan, "id", "") or "")
    checkpoint_plan_id = str(getattr(checkpoint, "source_plan_id", "") or "")
    if not checkpoint_id or not plan_id or checkpoint_plan_id != plan_id:
        raise FoundationInventoryError(
            "The checkpoint does not identify the accepted Round 1 plan"
        )
    round_number = int(getattr(checkpoint, "round_number", 0) or 0)
    if round_number != 1:
        raise FoundationInventoryError("Foundation checkpoint is not from Round 1")

    lineage_id = str(
        getattr(checkpoint, "session_lineage_id", None)
        or current_lineage_id(state)
    )
    receipts_by_step = _valid_foundation_receipts(
        state,
        round_number=round_number,
        plan_id=plan_id,
        lineage_id=lineage_id,
    )
    figure_keys = _figure_keys_by_step(plan)
    foundation_steps = []
    for step in getattr(plan, "steps", None) or []:
        try:
            step_id = int(getattr(step, "id", 0) or 0)
        except (TypeError, ValueError):
            continue
        step_receipts = receipts_by_step.get(step_id, [])
        if (
            step_id <= 0
            or (
                str(getattr(step, "status", "")) != "completed"
                and not step_receipts
            )
        ):
            continue
        foundation_steps.append(AcceptedFoundationStep(
            plan_step_id=step_id,
            title=str(getattr(step, "title", "") or "")[:300],
            method=str(getattr(step, "method", "") or "")[:600],
            evidence_execution_ids=step_receipts,
            figure_requirement_keys=figure_keys.get(step_id, []),
        ))

    cohort = active_cohort_identity(state)
    cohort_digest = str(cohort.get("cohort_digest") or "") or None
    inventory_id = _inventory_identity(lineage_id, plan_id, checkpoint_id)
    if plan_level_execution_ids is not None:
        selected_ids = list(plan_level_execution_ids)
    elif not list(getattr(plan, "steps", None) or []):
        # The checkpoint records the exact attempt set this boundary covers.
        # Re-scanning the whole history would also admit later and chat runs.
        selected_ids = _eligible_foundation_receipts(
            state,
            plan_id=plan_id,
            round_number=round_number,
            lineage_id=lineage_id,
            restrict_to=(
                getattr(checkpoint, "attempt_execution_ids_at_capture", None)
                or None
            ),
        )
    else:
        selected_ids = []
    inventory = AcceptedFoundationInventory(
        inventory_id=inventory_id,
        round_number=round_number,
        plan_id=plan_id,
        planning_stage=str(getattr(checkpoint, "planning_stage", "full") or "full"),
        lineage_id=lineage_id,
        provenance=provenance,
        adata_checkpoint_id=checkpoint_id,
        adata_source_preparation_ids=list(
            dict.fromkeys(
                str(value)
                for value in (
                    getattr(checkpoint, "source_preparation_ids_at_capture", None)
                    or []
                )
                if str(value or "").strip()
            )
        )[:32],
        cohort_digest=cohort_digest,
        steps=foundation_steps[:128],
        evidence_execution_ids=_bounded_plan_level_execution_ids(
            state, selected_ids
        ),
        # Structure keys are not currently captured at this boundary. Do not
        # issue a second scientific/runtime probe just to populate this field.
        observed_adata_structure={},
        accepted_at=getattr(checkpoint, "created_at", None) or datetime.now(),
    )

    inventories = list(getattr(state, "accepted_foundation_inventories", None) or [])
    replaced = False
    for index, existing in enumerate(inventories):
        if str(getattr(existing, "inventory_id", "")) == inventory_id:
            inventories[index] = inventory
            replaced = True
            break
    if not replaced:
        inventories.append(inventory)
    state.accepted_foundation_inventories = inventories[-_MAX_INVENTORIES:]
    return inventory


def _find_round1_plan(state: Any, plan_id: str) -> Optional[AnalysisPlan]:
    current_plan = getattr(state, "current_plan", None)
    if current_plan is not None and str(getattr(current_plan, "id", "")) == plan_id:
        try:
            return AnalysisPlan.model_validate(current_plan.model_dump(mode="python"))
        except Exception:
            return None
    for entry in reversed(getattr(state, "plan_versions", None) or []):
        if str(getattr(entry, "id", "")) != plan_id:
            continue
        try:
            return AnalysisPlan.model_validate(entry.model_dump(mode="python"))
        except Exception:
            return None
    for entry in reversed(getattr(state, "plan_dialogue_history", None) or []):
        if not isinstance(entry, dict) or entry.get("pi_decision") != "approved":
            continue
        raw_plan = entry.get("plan")
        if not isinstance(raw_plan, dict) or str(raw_plan.get("id") or "") != plan_id:
            continue
        try:
            return AnalysisPlan.model_validate(raw_plan)
        except Exception:
            return None
    return None


def _reconstruct_inventory_from_checkpoint(
    state: Any,
    checkpoint: Any,
    receipts_by_step: dict[int, list[str]],
) -> AcceptedFoundationInventory:
    """Rebuild only identities retained by a successful legacy boundary.

    Older staged sessions did not retain the Stage 1 plan after Stage 2 planning.
    The available Stage 1 checkpoint still host-stamps the plan, lineage, and
    attempt set. Keep titles and methods empty instead of inferring semantics from
    code or filenames.
    """
    lineage_id = str(getattr(checkpoint, "session_lineage_id", None) or "main")
    plan_id = str(getattr(checkpoint, "source_plan_id", "") or "")
    checkpoint_id = str(getattr(checkpoint, "checkpoint_id", "") or "")
    receipt_map = {
        str(getattr(receipt, "id", "")): receipt
        for receipt in (getattr(state, "code_history", None) or [])
    }
    cohort_digests = {
        str(getattr(receipt_map.get(execution_id), "cohort_digest", "") or "")
        for execution_ids in receipts_by_step.values()
        for execution_id in execution_ids
        if str(getattr(receipt_map.get(execution_id), "cohort_digest", "") or "")
    }
    inventory = AcceptedFoundationInventory(
        inventory_id=_inventory_identity(lineage_id, plan_id, checkpoint_id),
        round_number=1,
        plan_id=plan_id,
        planning_stage=str(
            getattr(checkpoint, "planning_stage", "stage1") or "stage1"
        ),
        lineage_id=lineage_id,
        provenance="reconstructed",
        adata_checkpoint_id=checkpoint_id,
        adata_source_preparation_ids=list(dict.fromkeys(
            str(value)
            for value in (
                getattr(checkpoint, "source_preparation_ids_at_capture", None) or []
            )
            if str(value or "").strip()
        ))[:32],
        cohort_digest=(next(iter(cohort_digests)) if len(cohort_digests) == 1 else None),
        steps=[
            AcceptedFoundationStep(
                plan_step_id=step_id,
                evidence_execution_ids=execution_ids[:_MAX_STEP_RECEIPTS],
            )
            for step_id, execution_ids in sorted(receipts_by_step.items())
        ][:128],
        observed_adata_structure={},
        accepted_at=getattr(checkpoint, "created_at", None) or datetime.now(),
    )
    inventories = list(getattr(state, "accepted_foundation_inventories", None) or [])
    inventories = [
        existing for existing in inventories
        if str(getattr(existing, "inventory_id", "")) != inventory.inventory_id
    ]
    state.accepted_foundation_inventories = (inventories + [inventory])[-_MAX_INVENTORIES:]
    return inventory


def _round1_plan_candidates(state: Any, *, require_approval: bool = False) -> list[AnalysisPlan]:
    """Return retained Round 1 plans without inventing one from prose."""
    candidates: list[AnalysisPlan] = []
    seen: set[str] = set()

    def add(raw: Any, *, round_hint: Optional[int] = None) -> None:
        if raw is None:
            return
        try:
            if hasattr(raw, "model_dump"):
                plan = AnalysisPlan.model_validate(raw.model_dump(mode="python"))
            elif isinstance(raw, dict):
                plan = AnalysisPlan.model_validate(raw)
            else:
                return
        except Exception:
            return
        plan_id = str(getattr(plan, "id", "") or "")
        if not plan_id or plan_id in seen:
            return
        plan_round = int(getattr(plan, "round_number", 0) or 0)
        effective_round = plan_round or int(round_hint or 0)
        if effective_round not in (0, 1):
            return
        seen.add(plan_id)
        candidates.append(plan)

    current = getattr(state, "current_plan", None)
    if current is not None and (not require_approval or current.status in {"approved", "executing"}):
        add(current)
    for entry in reversed(getattr(state, "plan_dialogue_history", None) or []):
        if not isinstance(entry, dict) or entry.get("pi_decision") != "approved":
            continue
        add(entry.get("plan"), round_hint=entry.get("round"))
    return candidates


def _state_is_pure_bulk(state: Any) -> bool:
    """Whether the session has bulk inputs and no single-cell input/evidence."""
    data_files = list(getattr(state, "data_files", None) or [])
    sequencing = [
        item for item in data_files
        if str(getattr(item, "section", "") or "") == "sequencing"
    ]
    has_bulk = False
    has_single_cell = False
    for item in sequencing:
        data_type = str(getattr(item, "data_type", "") or "")
        if data_type == "bulk RNA-seq":
            has_bulk = True
        elif data_type in {"scRNA-seq", "loom"}:
            has_single_cell = True
    if has_single_cell:
        return False
    if has_bulk:
        return True
    # Old sessions may no longer retain data_files. Only an explicit bulk
    # input/receipt set can stand in for the upload contract; absence is pending.
    modalities: set[str] = set()
    for receipt in getattr(state, "code_history", None) or []:
        modalities.update(
            str(value)
            for value in (getattr(receipt, "analysis_modalities", None) or [])
            if str(value)
        )
    if "single_cell" in modalities:
        return False
    return bool(getattr(state, "bulk_input_profiles", None)) or (
        bool(modalities) and "bulk_rna_seq" in modalities
    )


def _receipts_support_bulk(state: Any, execution_ids: Iterable[str]) -> bool:
    """Accept only receipts whose Host-derived modality is bulk RNA-seq."""
    by_id = {
        str(getattr(receipt, "id", "") or ""): receipt
        for receipt in (getattr(state, "code_history", None) or [])
    }
    selected = [
        by_id.get(str(execution_id))
        for execution_id in execution_ids
        if str(execution_id)
    ]
    selected = [receipt for receipt in selected if receipt is not None]
    if not selected:
        return False
    known_profiles = {
        str(getattr(profile, "id", "") or "")
        for profile in (getattr(state, "bulk_input_profiles", None) or [])
    }
    for receipt in selected:
        modalities = {
            str(value)
            for value in (getattr(receipt, "analysis_modalities", None) or [])
            if str(value)
        }
        if modalities:
            if "bulk_rna_seq" not in modalities:
                return False
            if "single_cell" in modalities:
                return False
            continue
        # Empty modality is accepted only when the existing Host bulk-input
        # contract supplies the profile identity. Unclassified code alone is
        # not promoted to a non-AnnData foundation.
        profile_ids = {
            str(value)
            for value in (getattr(receipt, "input_profile_ids", None) or [])
            if str(value)
        }
        if not profile_ids or not (profile_ids & known_profiles):
            return False
    return True


def _reconstruct_bulk_foundation_inventory(
    state: Any,
) -> Optional[AcceptedFoundationInventory]:
    """Rebuild a pure-bulk foundation from a retained plan and bulk receipts.

    No AnnData checkpoint is created or implied. If the retained Host records do
    not carry a successful bulk receipt for the exact accepted Round 1 plan, the
    evidence stays pending instead of borrowing a superseded version's receipts.
    """
    if not _state_is_pure_bulk(state):
        return None
    lineage_id = current_lineage_id(state)
    plan = _accepted_round1_foundation_plan(state, lineage_id)
    if plan is None:
        return None
    plan_id = str(getattr(plan, "id", "") or "")
    if not plan_id:
        return None
    has_steps = bool(list(getattr(plan, "steps", None) or []))
    if has_steps:
        receipts_by_step = _valid_foundation_receipts(
            state,
            round_number=1,
            plan_id=plan_id,
            lineage_id=lineage_id,
        )
        if not receipts_by_step:
            return None
        all_execution_ids = [
            execution_id
            for execution_ids in receipts_by_step.values()
            for execution_id in execution_ids
        ]
        if not _receipts_support_bulk(state, all_execution_ids):
            return None
        figure_keys = _figure_keys_by_step(plan)
        steps = []
        for step in getattr(plan, "steps", None) or []:
            try:
                step_id = int(getattr(step, "id", 0) or 0)
            except (TypeError, ValueError):
                continue
            step_receipts = receipts_by_step.get(step_id, [])
            # A bulk foundation is reconstructed only from retained successful
            # receipts. A completed status without its receipt is pending raw
            # evidence, not a substitute for it.
            if step_id <= 0 or not step_receipts:
                continue
            steps.append(AcceptedFoundationStep(
                plan_step_id=step_id,
                title=str(getattr(step, "title", "") or "")[:300],
                method=str(getattr(step, "method", "") or "")[:600],
                evidence_execution_ids=step_receipts,
                figure_requirement_keys=figure_keys.get(step_id, []),
            ))
        if not steps:
            return None
        evidence_execution_ids: list[str] = []
    else:
        all_execution_ids = _eligible_foundation_receipts(
            state,
            plan_id=plan_id,
            round_number=1,
            lineage_id=lineage_id,
        )
        if not all_execution_ids:
            return None
        if not _plan_level_bulk_support(state, all_execution_ids):
            return None
        steps = []
        evidence_execution_ids = _bounded_plan_level_execution_ids(
            state, all_execution_ids
        )
    receipt_map = {
        str(getattr(receipt, "id", "") or ""): receipt
        for receipt in (getattr(state, "code_history", None) or [])
    }
    cohort_digests = {
        str(getattr(receipt_map.get(execution_id), "cohort_digest", "") or "")
        for execution_id in all_execution_ids
        if str(
            getattr(receipt_map.get(execution_id), "cohort_digest", "") or ""
        )
    }
    inventory = AcceptedFoundationInventory(
        inventory_id=_inventory_identity(
            lineage_id, plan_id, "bulk-foundation"
        ),
        round_number=1,
        plan_id=plan_id,
        planning_stage=str(getattr(plan, "stage", "full") or "full"),
        lineage_id=lineage_id,
        provenance="reconstructed",
        adata_checkpoint_id=None,
        adata_source_preparation_ids=[],
        cohort_digest=(
            next(iter(cohort_digests)) if len(cohort_digests) == 1 else None
        ),
        steps=steps[:128],
        evidence_execution_ids=evidence_execution_ids,
        observed_adata_structure={},
        accepted_at=datetime.now(),
    )
    inventories = [
        existing for existing in (
            getattr(state, "accepted_foundation_inventories", None) or []
        )
        if str(getattr(existing, "inventory_id", ""))
        != inventory.inventory_id
    ]
    state.accepted_foundation_inventories = (
        inventories + [inventory]
    )[-_MAX_INVENTORIES:]
    return inventory


def reconstruct_foundation_inventory(state: Any) -> Optional[AcceptedFoundationInventory]:
    """Rebuild legacy identity from a retained plan or successful Host boundary."""
    lineage_id = current_lineage_id(state)
    checkpoints = sorted(
        (
            record
            for record in getattr(state, "adata_checkpoints", None) or []
            if str(getattr(record, "status", "")) == "available"
            and int(getattr(record, "round_number", 0) or 0) == 1
            and str(getattr(record, "boundary", "")) in {
                "stage1_complete", "round_complete",
            }
            and (getattr(record, "session_lineage_id", None) or "main") == lineage_id
            and str(getattr(record, "source_plan_id", "") or "")
        ),
        key=lambda item: (
            str(getattr(item, "boundary", "")) == "stage1_complete",
            getattr(item, "created_at", datetime.min),
        ),
        reverse=True,
    )
    for checkpoint in checkpoints:
        plan_id = str(getattr(checkpoint, "source_plan_id", "") or "")
        plan = _find_round1_plan(state, plan_id)
        receipts_by_step = _valid_foundation_receipts(
            state,
            round_number=1,
            plan_id=plan_id,
            lineage_id=lineage_id,
        )
        captured_attempt_ids = {
            str(value)
            for value in (
                getattr(checkpoint, "attempt_execution_ids_at_capture", None) or []
            )
            if str(value or "")
        }
        if captured_attempt_ids:
            receipts_by_step = {
                step_id: [
                    execution_id for execution_id in execution_ids
                    if execution_id in captured_attempt_ids
                ]
                for step_id, execution_ids in receipts_by_step.items()
            }
            receipts_by_step = {
                step_id: execution_ids
                for step_id, execution_ids in receipts_by_step.items()
                if execution_ids
            }
        if receipts_by_step:
            if plan is None:
                return _reconstruct_inventory_from_checkpoint(
                    state, checkpoint, receipts_by_step
                )
            for step in plan.steps:
                if int(getattr(step, "id", 0) or 0) in receipts_by_step:
                    step.status = "completed"
            try:
                inventory = capture_accepted_foundation_inventory(
                    state,
                    plan,
                    checkpoint,
                    provenance="reconstructed",
                )
            except (FoundationInventoryError, ValueError):
                continue
            return inventory
        # A text plan has no step ids. Its checkpoint still records the exact
        # attempt set this boundary covered; never widen that set by rescanning.
        if plan is None or list(getattr(plan, "steps", None) or []):
            continue
        plan_level_ids = _eligible_foundation_receipts(
            state,
            plan_id=plan_id,
            round_number=1,
            lineage_id=lineage_id,
            restrict_to=(
                getattr(checkpoint, "attempt_execution_ids_at_capture", None)
                or None
            ),
        )
        if not plan_level_ids:
            continue
        try:
            inventory = capture_accepted_foundation_inventory(
                state,
                plan,
                checkpoint,
                provenance="reconstructed",
                plan_level_execution_ids=plan_level_ids,
            )
        except (FoundationInventoryError, ValueError):
            continue
        return inventory
    # Pure-bulk sessions have no AnnData checkpoint by contract. They may still
    # have a retained approved plan and successful bulk execution receipts; that
    # is the only non-AnnData evidence accepted here. A missing receipt leaves
    # the foundation pending instead of fabricating checkpoint identity.
    try:
        return _reconstruct_bulk_foundation_inventory(state)
    except (FoundationInventoryError, ValueError):
        return None


def resolve_foundation_inventory(
    state: Any,
    *,
    reconstruct: bool = True,
) -> Optional[AcceptedFoundationInventory]:
    lineage_id = current_lineage_id(state)
    inventories = list(getattr(state, "accepted_foundation_inventories", None) or [])
    for inventory in reversed(inventories):
        if (getattr(inventory, "lineage_id", None) or "main") == lineage_id:
            return inventory
    if not reconstruct:
        return None
    return reconstruct_foundation_inventory(state)


def clone_foundation_inventories_for_branch(
    state: Any,
    *,
    source_lineage_id: str,
    branch_id: str,
) -> int:
    """Copy source-lineage inventory metadata into a restored child unchanged."""
    inventories = list(getattr(state, "accepted_foundation_inventories", None) or [])
    copies = []
    for inventory in inventories:
        if (getattr(inventory, "lineage_id", None) or "main") != source_lineage_id:
            continue
        existing = next(
            (
                candidate
                for candidate in inventories
                if str(getattr(candidate, "inventory_id", ""))
                == str(getattr(inventory, "inventory_id", ""))
                and str(getattr(candidate, "lineage_id", "") or "") == branch_id
            ),
            None,
        )
        if existing is not None:
            continue
        copies.append(inventory.model_copy(deep=True, update={
            "lineage_id": branch_id,
            "inherited_from_lineage_id": source_lineage_id,
            "provenance": "inherited",
        }))
    if copies:
        state.accepted_foundation_inventories = (inventories + copies)[-_MAX_INVENTORIES:]
    return len(copies)


def _bounded_inventory_projection(
    inventory: AcceptedFoundationInventory,
) -> dict[str, Any]:
    payload = inventory.model_dump(mode="json")
    payload["steps"] = [
        {
            "plan_step_id": step.plan_step_id,
            "title": step.title,
            "method": step.method,
            "status": step.status,
            "evidence_execution_ids": step.evidence_execution_ids[:12],
            "figure_requirement_keys": step.figure_requirement_keys[:12],
        }
        for step in inventory.steps
    ]
    payload["adata_source_preparation_ids"] = inventory.adata_source_preparation_ids[:16]
    payload["observed_adata_structure"] = {
        str(key): list(values)[:40]
        for key, values in list(inventory.observed_adata_structure.items())[:8]
    }
    return payload


def _render_inventory_identity(inventory: AcceptedFoundationInventory) -> str:
    """Bound explanatory context without cutting JSON or technical identities."""
    payload = _bounded_inventory_projection(inventory)

    def encode() -> str:
        return json.dumps(payload, ensure_ascii=False, sort_keys=True)

    text = encode()
    if len(text) > 9_000:
        for step in payload["steps"]:
            step.pop("method", None)
        text = encode()
    if len(text) > 9_000:
        # A step/checkpoint reference is sufficient; omitted receipt lists must
        # not invite the model to reconstruct UUIDs from prose or memory.
        for step, source in zip(payload["steps"], inventory.steps):
            step.pop("evidence_execution_ids", None)
            step.pop("figure_requirement_keys", None)
            step["execution_ids_omitted"] = len(source.evidence_execution_ids)
        payload["observed_adata_structure"] = {}
        text = encode()
    if len(text) > 9_000:
        # The schema bounds the number of steps. Retain every step identity
        # even when long descriptions would exhaust the context budget.
        payload = {
            "inventory_id": inventory.inventory_id,
            "round_number": inventory.round_number,
            "plan_id": inventory.plan_id,
            "lineage_id": inventory.lineage_id,
            "adata_checkpoint_id": inventory.adata_checkpoint_id,
            "plan_step_ids": [step.plan_step_id for step in inventory.steps],
            "execution_ids_omitted": True,
        }
        text = encode()
    return text


def render_innovation_scope_context(
    state: Any,
    *,
    plan: Any = None,
    phase: Optional[str] = None,
) -> str:
    """Render the single bounded scope/inventory block shared by all planners."""
    if not is_innovation_scope(state, plan, phase=phase):
        return ""
    inventory = resolve_foundation_inventory(state, reconstruct=True)
    inventory_text = (
        _render_inventory_identity(inventory)
        if inventory is not None
        else "No durable accepted Round 1 foundation inventory is currently available."
    )
    from .figure_followup import pending_figure_analysis_context

    pending_analysis_context = pending_figure_analysis_context(state)
    return f"""
## Innovation Scope Contract v{SCOPE_CONTRACT_VERSION}
Use the accepted Round 1 foundation below as prior input, not as default new work.
Accepted full-cohort loading, QC, doublet handling, normalization, dimensionality
reduction, standard clustering, marker calling, and annotation are not repeated by
default. Targeted subset work is legal; declare cohort_scope="subset" and state
the defined subset in the step. Sensitivity work should reuse existing measured
values. Declare relationship="revise" rather than silently replacing a prior
foundation decision, with requested_by="user" or "pi", a concrete reason, and
exact foundation references. New downstream work may declare relationship="new".
Current-round figure requirements describe current-round outputs only; do not
redeclare an earlier foundation figure merely to make it look current. Method
overlap alone is not a Host rejection criterion. Return scope_contract_version=1
and foundation_inventory_id at plan level, and analysis_scope for every step.
relationship="reuse" and "revise" also cover prior results outside this foundation inventory.
For those results, name the retained artifact or prior plan in input and reason;
leave foundation_refs empty unless this step also consumes foundation outputs.
For revise, retain requested_by="user" or "pi" and explain the revision reason.
Do not relabel reuse or revise as new just because its source is outside the foundation.
Unavailable scientific provenance is disclosed to the PI, not fabricated.

Accepted foundation inventory (Host-observed technical identity only):
{inventory_text}

Each analysis_scope must use relationship new|reuse|revise, cohort_scope full|subset,
foundation_refs (exact inventory_id, round_number, plan_id, plan_step_ids,
execution_ids, optional checkpoint_id), reason, and optional requested_by.
Copy identifiers exactly. You may reference plan_step_ids or checkpoint_id with
execution_ids=[]; never guess omitted execution IDs or splice UUID fragments.
""".strip() + pending_analysis_context


def render_innovation_text_context(
    state: Any,
    *,
    plan: Any = None,
    phase: Optional[str] = None,
    planning_stage: Optional[str] = None,
) -> str:
    """Neutral text-plan foundation context; no schema or step declarations."""
    if not is_innovation_scope(
        state, plan, phase=phase, planning_stage=planning_stage,
    ):
        return ""
    inventory = resolve_foundation_inventory(state, reconstruct=True)
    if inventory is None:
        identity = "No durable accepted foundation inventory is currently available."
    else:
        identity = _render_inventory_identity(inventory)
    return f"""
## Prior Foundation (technical identity only)
The accepted foundation below is prior input, not a default to repeat. Reuse
existing loading, QC, normalization, clustering, annotation and retained
results unless the approved text plan explicitly asks to revise them. Name the
retained plan or artifact when reusing work outside this inventory. Do not
invent execution IDs or scientific provenance. Unavailable provenance must be
disclosed, never reconstructed from prose.

{identity}
""".strip()
def _normalize_reference(reference: Any) -> dict[str, Any]:
    if hasattr(reference, "model_dump"):
        return reference.model_dump(mode="python")
    if isinstance(reference, dict):
        return reference
    raise PlanScopeValidationError("foundation reference must be an object")


def _validate_reference(
    reference: Any,
    inventory: AcceptedFoundationInventory,
) -> None:
    data = _normalize_reference(reference)
    errors = []
    if str(data.get("inventory_id") or "") != inventory.inventory_id:
        errors.append(
            "foundation reference names an unknown inventory_id: "
            f"received {data.get('inventory_id')!r}; "
            f"expected {inventory.inventory_id!r}. Copy the complete ID exactly."
        )
    if int(data.get("round_number", 0) or 0) != inventory.round_number:
        errors.append(
            f"foundation reference round_number does not match inventory; expected {inventory.round_number}"
        )
    if str(data.get("plan_id") or "") != inventory.plan_id:
        errors.append(
            f"foundation reference plan_id does not match inventory; expected {inventory.plan_id!r}"
        )

    inventory_steps = {step.plan_step_id: step for step in inventory.steps}
    step_ids = [int(value) for value in (data.get("plan_step_ids") or [])]
    execution_ids = [str(value) for value in (data.get("execution_ids") or [])]
    if len(step_ids) != len(set(step_ids)):
        errors.append("foundation reference has duplicate plan_step_ids")
    if len(execution_ids) != len(set(execution_ids)):
        errors.append("foundation reference has duplicate execution_ids")
    unknown_steps = sorted(set(step_ids) - set(inventory_steps))
    if unknown_steps:
        errors.append(
            f"foundation reference names unknown plan_step_ids: {unknown_steps}; "
            f"available plan_step_ids: {sorted(inventory_steps)}"
        )
    available_execution_ids = {
        value
        for step in inventory.steps
        for value in step.evidence_execution_ids
    }
    unknown_executions = sorted(set(execution_ids) - available_execution_ids)
    if unknown_executions:
        errors.append(
            "foundation reference names execution_ids not retained by the inventory: "
            f"{unknown_executions}"
        )
    if step_ids and execution_ids:
        selected_execution_ids = {
            value
            for step_id in step_ids if step_id in inventory_steps
            for value in inventory_steps[step_id].evidence_execution_ids
        }
        mismatched = set(execution_ids) - selected_execution_ids - set(unknown_executions)
        if mismatched:
            errors.append(
                "foundation execution_ids do not belong to the referenced plan_step_ids: "
                f"{sorted(mismatched)}"
            )
        if unknown_executions or mismatched:
            errors.append(
                "Available execution_ids for the referenced plan_step_ids: "
                f"{sorted(selected_execution_ids)[:12]}. Copy a retained ID exactly, "
                "or use the exact plan_step_ids with execution_ids=[]; do not guess IDs."
            )
    checkpoint_id = data.get("checkpoint_id")
    if checkpoint_id is not None and str(checkpoint_id) != str(
        inventory.adata_checkpoint_id or ""
    ):
        errors.append(
            "foundation checkpoint_id does not match inventory; "
            f"expected {inventory.adata_checkpoint_id!r}"
        )
    if not step_ids and not execution_ids and not checkpoint_id:
        errors.append(
            "foundation reference must identify a plan step, execution, or checkpoint"
        )
    if errors:
        raise PlanScopeValidationError("; ".join(errors))


def _collect_scope_errors(
    state: Any,
    plan: Any,
    inventory: AcceptedFoundationInventory,
) -> tuple[list[str], list[str]]:
    """Collect errors with Host-owned codes alongside human-readable text.

    Callers decide from ``error_codes``; the text is for the planner/user and is
    never parsed back into a decision.
    """
    errors: list[str] = []
    codes: list[str] = []
    if getattr(plan, "scope_contract_version", None) != SCOPE_CONTRACT_VERSION:
        errors.append(
            "Innovation plan must use scope_contract_version=1 before approval"
        )
        codes.append("scope_contract_version")
    if str(getattr(plan, "foundation_inventory_id", "") or "") != inventory.inventory_id:
        errors.append(
            "Innovation plan foundation_inventory_id does not resolve in the current lineage"
        )
        codes.append("foundation_inventory_id")
    if (inventory.lineage_id or "main") != current_lineage_id(state):
        errors.append(
            "Accepted foundation inventory belongs to another lineage"
        )
        codes.append("foundation_lineage")

    for step in getattr(plan, "steps", None) or []:
        scope = getattr(step, "analysis_scope", None)
        step_label = f"Innovation step {getattr(step, 'id', '?')}"
        if scope is None:
            errors.append(f"{step_label} is missing analysis_scope")
            codes.append("analysis_scope")
            continue
        refs = list(getattr(scope, "foundation_refs", None) or [])
        if len(refs) > _MAX_FOUNDATION_REFERENCES:
            errors.append(f"{step_label} analysis_scope has too many foundation references")
            codes.append("foundation_reference")
            continue
        ref_keys = []
        for reference_index, reference in enumerate(refs):
            try:
                data = _normalize_reference(reference)
            except PlanScopeValidationError as exc:
                errors.append(
                    f"{step_label} "
                    f"analysis_scope.foundation_refs[{reference_index}]: {exc}"
                )
                codes.append("foundation_reference")
                continue
            key = (
                str(data.get("inventory_id") or ""),
                str(data.get("plan_id") or ""),
                tuple(data.get("plan_step_ids") or []),
                tuple(data.get("execution_ids") or []),
                str(data.get("checkpoint_id") or ""),
            )
            ref_keys.append(key)
            try:
                _validate_reference(reference, inventory)
            except PlanScopeValidationError as exc:
                errors.append(
                    f"{step_label} "
                    f"analysis_scope.foundation_refs[{reference_index}]: {exc}"
                )
                codes.append("foundation_reference")
        if len(ref_keys) != len(set(ref_keys)):
            errors.append(f"{step_label} analysis_scope has duplicate foundation references")
            codes.append("foundation_reference")
        relationship = str(getattr(scope, "relationship", "") or "")
        # Reuse and revision may concern results outside the foundation inventory.
        # Validate every claimed identity, without inventing a foundation link.
        if relationship == "revise":
            if getattr(scope, "requested_by", None) not in {"user", "pi"}:
                errors.append(
                    f"{step_label} revises prior work "
                    "without requested_by='user' or 'pi'"
                )
                codes.append("revision_authority")
            if not str(getattr(scope, "reason", "") or "").strip():
                errors.append(
                    f"{step_label} revises prior work "
                    "without a reason"
                )
                codes.append("revision_authority")
    return errors, list(dict.fromkeys(codes))


def _available_foundation_sources(state: Any) -> list[str]:
    """List Host records a person could use to supply missing Round 1 evidence."""
    sources: list[str] = []
    for inventory in reversed(
        list(getattr(state, "accepted_foundation_inventories", None) or [])
    ):
        sources.append(
            "accepted_foundation_inventory:"
            + str(getattr(inventory, "inventory_id", "") or "unknown")
        )
    for plan in _round1_plan_candidates(state):
        sources.append("approved_round1_plan:" + str(plan.id))
    for checkpoint in getattr(state, "adata_checkpoints", None) or []:
        if str(getattr(checkpoint, "status", "") or "") == "available" and int(
            getattr(checkpoint, "round_number", 0) or 0
        ) == 1:
            sources.append(
                "adata_checkpoint:"
                + str(getattr(checkpoint, "checkpoint_id", "") or "unknown")
            )
    for receipt in getattr(state, "code_history", None) or []:
        if (
            str(getattr(receipt, "executor_run_kind", "") or "") == "ordinary"
            and int(getattr(receipt, "round_number", 0) or 0) == 1
            and str(getattr(receipt, "execution_status", "") or "")
            in {"succeeded", "partial"}
        ):
            sources.append(
                "execution_receipt:" + str(getattr(receipt, "id", "") or "unknown")
            )
    for profile in getattr(state, "bulk_input_profiles", None) or []:
        sources.append(
            "bulk_input_profile:" + str(getattr(profile, "id", "") or "unknown")
        )
    for preparation in getattr(state, "adata_source_preparations", None) or []:
        sources.append(
            "adata_source_preparation:"
            + str(getattr(preparation, "preparation_id", "") or "unknown")
        )
    return list(dict.fromkeys(sources))[:48]


def _foundation_missing_items(state: Any) -> list[str]:
    missing: list[str] = []
    if not list(getattr(state, "accepted_foundation_inventories", None) or []):
        missing.append("accepted Round 1 foundation inventory")
    lineage_id = current_lineage_id(state)
    plan = _accepted_round1_foundation_plan(state, lineage_id)
    has_steps = bool(plan is not None and list(getattr(plan, "steps", None) or []))
    receipt_ids: list[str] = []
    if plan is None:
        missing.append("approved Round 1 plan")
    elif has_steps:
        receipts_by_step = _valid_foundation_receipts(
            state,
            round_number=1,
            plan_id=str(getattr(plan, "id", "") or ""),
            lineage_id=lineage_id,
        )
        receipt_ids = list(dict.fromkeys(
            execution_id
            for execution_ids in receipts_by_step.values()
            for execution_id in execution_ids
        ))
    else:
        receipt_ids = _eligible_foundation_receipts(
            state,
            plan_id=str(getattr(plan, "id", "") or ""),
            round_number=1,
            lineage_id=lineage_id,
        )
    if not receipt_ids:
        missing.append("successful Round 1 execution receipts")
    if _state_is_pure_bulk(state):
        if plan is None:
            has_bulk_evidence = False
        elif has_steps:
            has_bulk_evidence = _receipts_support_bulk(state, receipt_ids)
        else:
            has_bulk_evidence = _plan_level_bulk_support(state, receipt_ids)
        if not has_bulk_evidence:
            missing.append("bulk RNA-seq execution evidence")
    elif not any(
        str(getattr(checkpoint, "status", "") or "") == "available"
        and int(getattr(checkpoint, "round_number", 0) or 0) == 1
        for checkpoint in (getattr(state, "adata_checkpoints", None) or [])
    ):
        missing.append("available Round 1 AnnData checkpoint")
    return missing


def foundation_evidence_report(state: Any) -> dict[str, Any]:
    """Typed statement of whether durable Round 1 evidence exists.

    Recovery is attempted once via the same inventory resolver used by scope
    validation. The report never reads model text and never invents a
    checkpoint for a bulk-only session.
    """
    inventory = resolve_foundation_inventory(state, reconstruct=True)
    if inventory is not None:
        return {
            "status": "available",
            "available": True,
            "inventory_id": inventory.inventory_id,
            "provenance": inventory.provenance,
            "adata_checkpoint_id": inventory.adata_checkpoint_id,
            "missing": [],
            "available_sources": _available_foundation_sources(state),
            "next_action": "execute",
        }
    missing = _foundation_missing_items(state)
    decision = foundation_decision_candidate(state)
    return {
        "status": "pending",
        "available": False,
        "inventory_id": None,
        "provenance": None,
        "adata_checkpoint_id": None,
        "missing": missing,
        "available_sources": _available_foundation_sources(state),
        "decision_available": decision is not None,
        "decision": decision,
        "next_action": "user_decision" if decision else "wait_for_input",
        "detail": (
            "Missing: " + ", ".join(missing or ["accepted Round 1 foundation"])
            + ". Available Host sources: "
            + (", ".join(_available_foundation_sources(state)) or "none")
        ),
    }


def _evaluate_innovation_plan_scope(
    state: Any,
    plan: Any,
    *,
    allow_legacy_approved: bool,
    recover: bool,
    inventory: Optional[AcceptedFoundationInventory] = None,
) -> PlanScopeValidationResult:
    if not is_innovation_scope(state, plan):
        return PlanScopeValidationResult(status=PlanScopeStatus.VALID)
    if allow_legacy_approved and getattr(plan, "scope_contract_version", None) is None:
        return PlanScopeValidationResult(status=PlanScopeStatus.VALID)
    if inventory is None:
        inventory = resolve_foundation_inventory(state, reconstruct=recover)
    if inventory is None:
        missing = _foundation_missing_items(state)
        return PlanScopeValidationResult(
            status=PlanScopeStatus.EVIDENCE_MISSING,
            errors=[
                "Accepted Round 1 foundation identity is unavailable; no Host "
                "record currently supplies the required evidence"
            ],
            error_codes=["foundation_evidence_missing"],
            missing=missing,
            available_sources=_available_foundation_sources(state),
            detail=(
                "Missing: " + ", ".join(missing or ["accepted Round 1 foundation"])
                + ". Available Host sources: "
                + (", ".join(_available_foundation_sources(state)) or "none")
            ),
        )
    errors, codes = _collect_scope_errors(state, plan, inventory)
    if not errors:
        return PlanScopeValidationResult(
            status=PlanScopeStatus.VALID,
            inventory=inventory,
        )
    correctable_codes = {
        "scope_contract_version", "foundation_inventory_id",
    }
    status = (
        PlanScopeStatus.SCOPE_CORRECTABLE
        if codes and set(codes) <= correctable_codes
        else PlanScopeStatus.INVALID
    )
    return PlanScopeValidationResult(
        status=status,
        errors=errors,
        error_codes=codes,
        inventory=inventory,
        detail="\n".join(errors),
    )


def plan_scope_correction_key(
    state: Any,
    plan: Any = None,
    *,
    task_key: Optional[str] = None,
) -> str:
    """Stable scope-correction context; deliberately excludes the plan UUID."""
    lineage_id = current_lineage_id(state)
    round_number = int(
        getattr(plan, "round_number", 0)
        or getattr(state, "current_round", 0)
        or 0
    )
    stage = str(
        getattr(plan, "stage", None)
        or getattr(getattr(state, "analysis_phase", None), "value", "")
        or "full"
    )
    task = str(task_key or "").strip()
    if not task:
        task = str(
            getattr(state, "execution_revision_task_key", "") or ""
        ).strip()
    if not task:
        direction = str(
            getattr(state, "current_round_direction", "") or ""
        ).strip()
        if direction:
            task = hashlib.sha256(direction.encode("utf-8")).hexdigest()[:16]
    return f"{lineage_id}:{round_number}:{stage}:scope:{task or 'task'}"


def scope_correction_budget(
    state: Any,
    plan: Any = None,
    *,
    task_key: Optional[str] = None,
) -> dict[str, Any]:
    key = plan_scope_correction_key(state, plan, task_key=task_key)
    attempts = int(
        (getattr(state, "plan_scope_correction_attempts", None) or {}).get(key, 0)
    )
    return {
        "key": key,
        "attempts": attempts,
        "limit": MAX_PLAN_SCOPE_CORRECTION_ATTEMPTS,
        "remaining": max(0, MAX_PLAN_SCOPE_CORRECTION_ATTEMPTS - attempts),
        "available": attempts < MAX_PLAN_SCOPE_CORRECTION_ATTEMPTS,
    }


def consume_plan_scope_correction(
    state: Any,
    plan: Any = None,
    *,
    task_key: Optional[str] = None,
) -> bool:
    """Spend the independent, one-shot scope correction budget."""
    budget = scope_correction_budget(state, plan, task_key=task_key)
    if not budget["available"]:
        return False
    attempts = dict(getattr(state, "plan_scope_correction_attempts", None) or {})
    attempts[budget["key"]] = int(budget["attempts"]) + 1
    state.plan_scope_correction_attempts = attempts
    return True


def correct_innovation_plan_scope(
    state: Any,
    plan: Any,
    result: PlanScopeValidationResult,
) -> list[str]:
    """Repair only Host-checkable identity fields, never scientific scope."""
    changed: list[str] = []
    inventory = result.inventory or resolve_foundation_inventory(
        state, reconstruct=False
    )

    def get_field(name: str) -> Any:
        if isinstance(plan, dict):
            return plan.get(name)
        return getattr(plan, name, None)

    def set_field(name: str, value: Any) -> None:
        if isinstance(plan, dict):
            plan[name] = value
        else:
            setattr(plan, name, value)

    if get_field("scope_contract_version") != SCOPE_CONTRACT_VERSION:
        set_field("scope_contract_version", SCOPE_CONTRACT_VERSION)
        changed.append("scope_contract_version")
    if inventory is not None:
        expected = inventory.inventory_id
        if str(get_field("foundation_inventory_id") or "") != expected:
            set_field("foundation_inventory_id", expected)
            changed.append("foundation_inventory_id")
    return changed


def validate_plan_scope_for_approval(
    state: Any,
    plan: Any,
    *,
    allow_legacy_approved: bool = False,
    recover: bool = True,
    consume_correction: bool = True,
    task_key: Optional[str] = None,
) -> PlanScopeValidationResult:
    """Return one typed decision; recover and auto-correct at most once each.

    Ordering is intentional: missing first-round evidence is checked before
    structural repair, because a repairable plan cannot be approved against an
    inventory that does not exist. Recovery runs once, then the same check is
    repeated. A correctable scope is corrected once and the same check is rerun.
    """
    result = _evaluate_innovation_plan_scope(
        state,
        plan,
        allow_legacy_approved=allow_legacy_approved,
        recover=False,
    )
    if result.evidence_missing and recover:
        inventory = resolve_foundation_inventory(state, reconstruct=True)
        result = _evaluate_innovation_plan_scope(
            state,
            plan,
            allow_legacy_approved=allow_legacy_approved,
            recover=False,
            inventory=inventory,
        )
        result.recovered = True
    if result.scope_correctable:
        from backend.models.plan_text import plan_body

        text_plan = (
            bool(str(plan_body(plan) or "").strip())
            and not list(getattr(plan, "steps", None) or [])
        )
        host_binding = text_plan and set(result.error_codes or []) <= {
            "scope_contract_version", "foundation_inventory_id",
        }
        if host_binding:
            # A text plan has no structured reference the model could repair.
            # The Host writes the two technical identities directly and does
            # not spend the bounded scope-correction budget.
            recovered = bool(result.recovered)
            inventory = result.inventory
            correct_innovation_plan_scope(state, plan, result)
            result = _evaluate_innovation_plan_scope(
                state,
                plan,
                allow_legacy_approved=allow_legacy_approved,
                recover=False,
                inventory=inventory,
            )
            result.corrected = True
            result.corrected_by = "host_text_plan_binding"
            result.recovered = recovered
        elif consume_correction:
            if consume_plan_scope_correction(state, plan, task_key=task_key):
                recovered = bool(result.recovered)
                inventory = result.inventory
                correct_innovation_plan_scope(state, plan, result)
                result = _evaluate_innovation_plan_scope(
                    state,
                    plan,
                    allow_legacy_approved=allow_legacy_approved,
                    recover=False,
                    inventory=inventory,
                )
                result.corrected = True
                result.corrected_by = "bounded_correction"
                result.recovered = recovered
            else:
                result = PlanScopeValidationResult(
                    status=PlanScopeStatus.INVALID,
                    errors=list(result.errors) + [
                        "The one-shot Innovation scope correction budget for this "
                        "lineage/round/stage/task is already spent."
                    ],
                    error_codes=list(result.error_codes) + [
                        "scope_correction_exhausted"
                    ],
                    inventory=result.inventory,
                    detail=(
                        result.detail
                        + "\nThe one-shot Innovation scope correction budget for this "
                        "lineage/round/stage/task is already spent."
                    ),
                )
    return result


def validate_innovation_plan_scope(
    state: Any,
    plan: Any,
    *,
    allow_legacy_approved: bool = False,
) -> None:
    """Validate structured declarations and exact references, never semantics."""
    result = _evaluate_innovation_plan_scope(
        state,
        plan,
        allow_legacy_approved=allow_legacy_approved,
        recover=True,
    )
    if result.valid:
        return result
    if result.evidence_missing:
        # Missing Host evidence is a different cause from a malformed scope
        # declaration. Keep the types separate so callers can wait for a real
        # source instead of asking the planner to repair prose.
        raise FoundationInventoryError(
            "Accepted Round 1 foundation identity is unavailable; reconstruct it from "
            "an approved retained plan and successful receipts before approving this plan"
        )
    raise PlanScopeValidationError(result.detail or "\n".join(result.errors))


def innovation_inventory_id(state: Any, plan: Any = None) -> Optional[str]:
    inventory = resolve_foundation_inventory(state, reconstruct=True)
    return inventory.inventory_id if inventory is not None else None
