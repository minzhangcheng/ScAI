"""Durable working-memory records for the bioinformatics executor.

These models intentionally contain no raw code or live kernel handles. Kernel
state is probed at run start; this module stores only the lineage, design-map
and bounded Supervisor-handoff records that must survive restart.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Literal, Optional
import uuid

from pydantic import BaseModel, Field


class DesignMap(BaseModel):
    data_type: str = ""
    object_name: str = ""
    sample_key: Dict[str, str] = Field(default_factory=dict)
    sample_to_group: Dict[str, str] = Field(default_factory=dict)
    group_key: Optional[str] = None
    # Accepted records that contributed to this object/key mapping. Internal
    # provenance used for verification; not a scientific field.
    contributing_group_ids: List[str] = Field(default_factory=list)
    # True when construction detected a conflict or a host-token mismatch.
    # Verification must never overwrite this with a count-only success.
    construction_conflict: bool = False
    construction_reason: str = ""
    source: Literal["profiling", "upload_records"] = "profiling"
    verified: bool = False
    evidence: str = ""


class DesignObservation(BaseModel):
    """One host-observed design view for one object/map in one execution."""

    map_id: str = ""
    object_name: str = ""
    data_type: str = ""
    map_verified: bool = False
    construction_conflict: bool = False
    contributing_group_ids: List[str] = Field(default_factory=list)
    matched_by: str = ""
    measurable: bool = False
    complete: bool = False
    truncated: bool = False
    omitted_samples: int = 0
    sample_key_kind: str = ""
    sample_key_value: str = ""
    samples_before: List[str] = Field(default_factory=list)
    samples_after: List[str] = Field(default_factory=list)
    sample_to_group_before: Dict[str, str] = Field(default_factory=dict)
    sample_to_group_after: Dict[str, str] = Field(default_factory=dict)
    samples_added: List[str] = Field(default_factory=list)
    samples_removed: List[str] = Field(default_factory=list)
    samples_moved: Dict[str, str] = Field(default_factory=dict)
    group_changes: List[str] = Field(default_factory=list)
    cell_counts_before: Dict[str, int] = Field(default_factory=dict)
    cell_counts_after: Dict[str, int] = Field(default_factory=dict)
    cell_loss_fraction: Dict[str, float] = Field(default_factory=dict)
    over_half_loss_samples: List[str] = Field(default_factory=list)
    not_measurable_reason: str = ""


class KernelObjectFingerprint(BaseModel):
    object_name: str
    kind: Literal["anndata"] = "anndata"
    shape: List[int] = Field(default_factory=list)
    key_sets: Dict[str, List[str]] = Field(default_factory=dict)
    scale_class: Optional[str] = None
    raw_present: bool = False
    log1p_present: bool = False
    value_hashes: Dict[str, str] = Field(default_factory=dict)
    digest: str = ""


class KernelDiff(BaseModel):
    status: Literal["complete", "partial", "unknown"] = "unknown"
    reason: str = ""
    truncated: bool = False
    created: List[str] = Field(default_factory=list)
    replaced: List[str] = Field(default_factory=list)
    deleted: List[str] = Field(default_factory=list)
    added_keys: Dict[str, List[str]] = Field(default_factory=dict)
    removed_keys: Dict[str, List[str]] = Field(default_factory=dict)
    changed_keys: Dict[str, List[str]] = Field(default_factory=dict)
    scale_changes: Dict[str, str] = Field(default_factory=dict)
    omitted_objects: int = 0


class KernelWriteEvent(BaseModel):
    execution_id: str
    object_name: str
    changes: List[str] = Field(default_factory=list)
    targets: List[str] = Field(default_factory=list)
    purpose: str = ""
    mutators: List[str] = Field(default_factory=list)
    observed: Literal["complete", "partial", "unknown"] = "unknown"
    fingerprint: Optional[KernelObjectFingerprint] = None
    round_number: int = 0
    created_at: datetime = Field(default_factory=datetime.now)


class ObjectLineage(BaseModel):
    events: List[KernelWriteEvent] = Field(default_factory=list)
    latest_execution_id: Optional[str] = None
    last_fingerprint: Optional[KernelObjectFingerprint] = None
    unconfirmed: bool = False
    unconfirmed_reason: str = ""


class HandoffItem(BaseModel):
    kind: Literal[
        "done", "parameters", "not_done", "caution", "abandoned", "next",
    ]
    text: str
    execution_ids: List[str] = Field(default_factory=list)


class HandoffRecord(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    run_key: str
    run_kind: str = "ordinary"
    run_scope_id: Optional[str] = None
    settlement_scope_id: Optional[str] = None
    dispatch_id: Optional[str] = None
    round_number: int = 0
    planning_stage: str = "full"
    items: List[HandoffItem] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=datetime.now)


class AnalysisJournal(BaseModel):
    version: int = 1
    objects: Dict[str, ObjectLineage] = Field(default_factory=dict)
    cluster_columns: Dict[str, List[str]] = Field(default_factory=dict)
    handoffs: List[HandoffRecord] = Field(default_factory=list)
    # One durable attempt marker per exact executor/dispatch run.  A failed
    # callback is not retried on reload.
    handoff_attempt_keys: List[str] = Field(default_factory=list)
    processed_execution_ids: List[str] = Field(default_factory=list)
    # Reserved for Phase 2. Phase M never writes rejected attempts.
    rejected_attempts: List[Dict[str, Any]] = Field(default_factory=list)
