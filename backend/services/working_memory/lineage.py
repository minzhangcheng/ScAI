"""Kernel diff, durable write lineage, and run-start confirmation."""
from __future__ import annotations

import hashlib
import json
from typing import Any, Dict, Iterable, List, Optional, Tuple

from ...models.schema_parts.working_memory import (
    KernelDiff,
    KernelObjectFingerprint,
    KernelWriteEvent,
    ObjectLineage,
)
from .probe import ProbeOutcome, canonical_json, fingerprint_from_object, objects_by_name

MAX_DIFF_NAMES = 200
MAX_DIFF_KEYS = 40


def map_id_for_value(value: Dict[str, Any]) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()[:20]


def managed_names_for(sandbox: Any) -> List[str]:
    getter = getattr(sandbox, "host_managed_global_names", None)
    if not callable(getter):
        return []
    try:
        return sorted(str(name) for name in (getter() or []))
    except Exception:
        return []


def build_probe_spec(
    state: Any,
    *,
    maps: Optional[Iterable[Any]] = None,
    managed_names: Optional[Iterable[str]] = None,
) -> Dict[str, Any]:
    journal = getattr(state, "analysis_journal", None)
    source_maps = list(maps if maps is not None else (getattr(state, "design_maps", None) or []))
    map_specs = []
    for item in source_maps[:32]:
        if hasattr(item, "model_dump"):
            payload = item.model_dump(mode="json")
        else:
            payload = dict(item or {})
        sample_key = payload.get("sample_key") or {}
        object_name = str(payload.get("object_name") or "")
        map_specs.append({
            "map_id": map_id_for_value({
                "data_type": payload.get("data_type"),
                "object_name": object_name,
                "sample_key": sample_key,
                "group_key": payload.get("group_key"),
            }),
            "object_name": object_name,
            "data_type": str(payload.get("data_type") or ""),
            "sample_key": dict(sample_key),
            "group_key": payload.get("group_key"),
        })
    cluster_columns = dict(getattr(journal, "cluster_columns", None) or {})
    for owner in (getattr(state, "annotation_record", None),
                  getattr(state, "annotation_state", None)):
        source = getattr(owner, "annotation_source", None) or {}
        name, key = source.get("var"), source.get("cluster_key")
        if isinstance(name, str) and name and isinstance(key, str) and key:
            cluster_columns[name] = list(dict.fromkeys(
                [key, *(cluster_columns.get(name) or [])]
            ))
    active = str(
        ((getattr(state, "sandbox_state", None) or {}).get(
            "resolved_adata_source_context_v1", {}
        ) or {}).get("active_adata_var")
        or ""
    )
    return {
        "probe_version": 1,
        "active_adata_var": active,
        "design_maps": map_specs,
        "spec_truncated": len(source_maps) > 32,
        "cluster_columns": cluster_columns,
        "managed_names": sorted(str(n) for n in (managed_names or [])),
    }


def _objects(probe: Optional[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    return objects_by_name(probe)


def _complete_object(obj: Dict[str, Any]) -> bool:
    return bool(obj.get("complete"))


def _diff_key_sets(
    before: Dict[str, Any], after: Dict[str, Any],
) -> Tuple[Dict[str, List[str]], Dict[str, List[str]], bool]:
    added: Dict[str, List[str]] = {}
    removed: Dict[str, List[str]] = {}
    truncated = False
    bkeys = before.get("key_sets") or {}
    akeys = after.get("key_sets") or {}
    for ns in sorted(set(bkeys) | set(akeys)):
        b = set(str(v) for v in (bkeys.get(ns) or []))
        a = set(str(v) for v in (akeys.get(ns) or []))
        add = sorted(a - b)
        rem = sorted(b - a)
        if add:
            if len(add) > MAX_DIFF_KEYS:
                add = add[:MAX_DIFF_KEYS]
                truncated = True
            added[ns] = add
        if rem:
            if len(rem) > MAX_DIFF_KEYS:
                rem = rem[:MAX_DIFF_KEYS]
                truncated = True
            removed[ns] = rem
    return added, removed, truncated


def _changed_hashes(
    before: Dict[str, Any], after: Dict[str, Any],
) -> Tuple[List[str], bool]:
    b = dict(before.get("value_hashes") or {})
    a = dict(after.get("value_hashes") or {})
    changed = []
    for key in sorted(set(a) & set(b)):
        if a[key] != b[key]:
            changed.append(key)
    truncated = False
    if len(changed) > MAX_DIFF_KEYS:
        changed = changed[:MAX_DIFF_KEYS]
        truncated = True
    return changed, truncated


def compute_kernel_diff(
    before: ProbeOutcome, after: ProbeOutcome,
) -> KernelDiff:
    if not before.ok or not after.ok:
        return KernelDiff(
            status="unknown",
            reason=before.reason or after.reason or "probe unavailable",
        )
    before_objs = _objects(before.probe)
    after_objs = _objects(after.probe)
    before_complete = before.complete
    after_complete = after.complete
    diff = KernelDiff(
        status="complete" if before_complete and after_complete else "partial",
        omitted_objects=max(
            int(before.probe.get("omitted_object_count") or 0),
            int(after.probe.get("omitted_object_count") or 0),
        ),
    )
    truncated = False
    # Collection edits are asserted only when both sides describe a complete
    # AnnData inventory. A partial observation proves nothing about absence.
    if before_complete:
        created = sorted(set(after_objs) - set(before_objs))
        if len(created) > MAX_DIFF_NAMES:
            created = created[:MAX_DIFF_NAMES]
            truncated = True
        diff.created = [n for n in created if after_objs[n].get("kind") == "anndata"]
    if before_complete and after_complete:
        deleted = sorted(set(before_objs) - set(after_objs))
        if len(deleted) > MAX_DIFF_NAMES:
            deleted = deleted[:MAX_DIFF_NAMES]
            truncated = True
        diff.deleted = [n for n in deleted if before_objs[n].get("kind") == "anndata"]
    for name in sorted(set(before_objs) & set(after_objs)):
        bo = before_objs[name]
        ao = after_objs[name]
        bo_ann = bo.get("kind") == "anndata"
        ao_ann = ao.get("kind") == "anndata"
        if bo_ann and not ao_ann:
            if after_complete and name not in diff.deleted:
                diff.deleted.append(name)
            continue
        if ao_ann and not bo_ann:
            if before_complete and name not in diff.created:
                diff.created.append(name)
            continue
        if not bo_ann or not ao_ann:
            continue
        if not (_complete_object(bo) and _complete_object(ao)):
            continue
        bt = str(bo.get("object_token") or "")
        at = str(ao.get("object_token") or "")
        if bt and at and bt != at:
            diff.replaced.append(name)
        added, removed, key_trunc = _diff_key_sets(bo, ao)
        for ns, vals in added.items():
            diff.added_keys[f"{name}:{ns}"] = vals
        for ns, vals in removed.items():
            diff.removed_keys[f"{name}:{ns}"] = vals
        changed, hash_trunc = _changed_hashes(bo, ao)
        if changed:
            diff.changed_keys[name] = changed
        bscale = str(bo.get("scale_class") or "")
        ascale = str(ao.get("scale_class") or "")
        if bscale and ascale and bscale != ascale:
            diff.scale_changes[name] = f"{bscale}->{ascale}"
        if key_trunc or hash_trunc:
            truncated = True
    if len(diff.created) > MAX_DIFF_NAMES:
        diff.created = diff.created[:MAX_DIFF_NAMES]
        truncated = True
    if len(diff.deleted) > MAX_DIFF_NAMES:
        diff.deleted = diff.deleted[:MAX_DIFF_NAMES]
        truncated = True
    if len(diff.replaced) > MAX_DIFF_NAMES:
        diff.replaced = diff.replaced[:MAX_DIFF_NAMES]
        truncated = True
    if len(diff.scale_changes) > MAX_DIFF_NAMES:
        diff.scale_changes = dict(list(diff.scale_changes.items())[:MAX_DIFF_NAMES])
        truncated = True
    for mapping in (diff.added_keys, diff.removed_keys, diff.changed_keys):
        if len(mapping) > MAX_DIFF_NAMES:
            trimmed = dict(list(mapping.items())[:MAX_DIFF_NAMES])
            mapping.clear()
            mapping.update(trimmed)
            truncated = True
    if diff.omitted_objects:
        truncated = True
    diff.truncated = bool(truncated)
    if diff.truncated and diff.status == "complete":
        diff.status = "partial"
    return diff


def _fingerprint(obj: Dict[str, Any]) -> KernelObjectFingerprint:
    return KernelObjectFingerprint(**fingerprint_from_object(obj))


def _event_changes(
    name: str, diff: KernelDiff, before: Dict[str, Any], after: Dict[str, Any],
) -> Tuple[List[str], List[str]]:
    changes: List[str] = []
    targets: List[str] = []
    if name in diff.created:
        changes.append("created")
        targets.append(f"{name}:object")
    if name in diff.replaced:
        changes.append("replaced object (transient identity changed)")
        targets.append(f"{name}:object")
    if name in diff.deleted:
        changes.append("deleted object")
        targets.append(f"{name}:object")
    bshape = list(before.get("shape") or [])
    ashape = list(after.get("shape") or [])
    if bshape != ashape:
        changes.append(f"shape {bshape} -> {ashape}")
        targets.append(f"{name}:shape")
    for compound, vals in diff.added_keys.items():
        obj, _, ns = compound.partition(":")
        if obj == name:
            for key in vals:
                changes.append(f"{ns}['{key}'] added")
                targets.append(f"{name}:{ns}:{key}")
    for compound, vals in diff.removed_keys.items():
        obj, _, ns = compound.partition(":")
        if obj == name:
            for key in vals:
                changes.append(f"{ns}['{key}'] removed")
                targets.append(f"{name}:{ns}:{key}")
    for key in diff.changed_keys.get(name, []):
        changes.append(f"{key} value changed")
        targets.append(f"{name}:{key}")
    if name in diff.scale_changes:
        changes.append(f"scale {diff.scale_changes[name]}")
        targets.append(f"{name}:X:scale")
    return changes, targets


def _journal(state: Any):
    journal = getattr(state, "analysis_journal", None)
    if journal is None:
        from ...models.schema_parts.working_memory import AnalysisJournal
        state.analysis_journal = AnalysisJournal()
        journal = state.analysis_journal
    return journal


def record_execution_lineage(
    state: Any,
    receipt: Any,
    before: ProbeOutcome,
    after: ProbeOutcome,
    *,
    mutators: Optional[List[Dict[str, Any]]] = None,
    purpose_text: str = "",
) -> None:
    """Upsert one execution's durable write events. Never evicts history."""
    journal = _journal(state)
    execution_id = str(getattr(receipt, "id", "") or "")
    if not execution_id:
        return
    if execution_id in journal.processed_execution_ids:
        return
    if any(
        event.execution_id == execution_id
        for lineage in journal.objects.values()
        for event in lineage.events
    ):
        return
    journal.processed_execution_ids.append(execution_id)
    diff = getattr(receipt, "kernel_diff", None) or KernelDiff()
    if not before.ok or not after.ok:
        # One side is unobserved. We may record that the execution touched a
        # live object, but it is not a write baseline and cannot support any
        # created/replaced/shape/key claim.
        visible = after if after.ok else before
        for name, obj in sorted(_objects(visible.probe).items()):
            if obj.get("kind") != "anndata":
                continue
            lineage = journal.objects.get(name)
            if lineage is None:
                lineage = ObjectLineage()
                journal.objects[name] = lineage
            lineage.events.append(KernelWriteEvent(
                execution_id=execution_id,
                object_name=name,
                changes=["effect not observed (kernel probe partial or unavailable)"],
                targets=[],
                purpose=str(purpose_text or "")[:500],
                observed="partial",
                fingerprint=None,
                round_number=int(getattr(receipt, "round_number", 0) or 0),
            ))
            if lineage.last_fingerprint is not None:
                lineage.unconfirmed = True
                lineage.unconfirmed_reason = "latest write effect not fully observed"
        return
    if diff.status != "complete":
        visible = after if after.ok else before
        for name, obj in sorted(_objects(visible.probe).items()):
            if obj.get("kind") != "anndata":
                continue
            lineage = journal.objects.get(name)
            if lineage is None:
                lineage = ObjectLineage()
                journal.objects[name] = lineage
            lineage.events.append(KernelWriteEvent(
                execution_id=execution_id,
                object_name=name,
                changes=["effect not observed (probe partial or truncated)"],
                targets=[],
                purpose=str(purpose_text or "")[:500],
                observed="partial",
                fingerprint=None,
                round_number=int(getattr(receipt, "round_number", 0) or 0),
            ))
            if lineage.last_fingerprint is not None:
                lineage.unconfirmed = True
                lineage.unconfirmed_reason = "latest write effect not fully observed"
        return
    before_objs = _objects(before.probe)
    after_objs = _objects(after.probe) if after.ok else {}
    mutator_targets: Dict[str, List[str]] = {}
    for item in mutators or []:
        target = str(item.get("target") or "")
        mutator = str(item.get("mutator") or "")
        if target and mutator:
            mutator_targets.setdefault(target, []).append(mutator)
    for name in sorted(set(before_objs) | set(after_objs)):
        bo = before_objs.get(name, {})
        ao = after_objs.get(name, {})
        if bo and bo.get("kind") != "anndata":
            bo = {}
        if ao and ao.get("kind") != "anndata":
            ao = {}
        if not bo and not ao:
            continue
        changes, targets = _event_changes(name, diff, bo, ao) if bo or ao else ([], [])
        static = sorted(set(mutator_targets.get(name) or []))
        has_observed_effect = bool(changes)
        if static:
            changes.append(
                "static representation-mutator mention (" + ", ".join(static) + ")"
            )
        if not changes:
            continue
        observed = "unknown"
        fingerprint = None
        after_complete = bool(ao and ao.get("complete"))
        if has_observed_effect and after.ok and after_complete:
            fingerprint = _fingerprint(ao)
            observed = "complete"
        elif has_observed_effect and name in diff.deleted:
            observed = "complete"
        elif has_observed_effect and after.ok:
            observed = "partial"
        elif has_observed_effect and (before.ok or after.ok):
            observed = "partial"
        lineage = journal.objects.get(name)
        if lineage is None:
            lineage = ObjectLineage()
            journal.objects[name] = lineage
        event = KernelWriteEvent(
            execution_id=execution_id,
            object_name=name,
            changes=changes,
            targets=list(dict.fromkeys(targets)),
            purpose=str(purpose_text or "")[:500],
            mutators=static,
            observed=observed,
            fingerprint=fingerprint,
            round_number=int(getattr(receipt, "round_number", 0) or 0),
        )
        lineage.events.append(event)
        if event.targets:
            lineage.latest_execution_id = execution_id
        if (
            has_observed_effect
            and observed == "complete"
            and fingerprint is not None
            and diff.status == "complete"
        ):
            lineage.last_fingerprint = fingerprint
            lineage.unconfirmed = False
            lineage.unconfirmed_reason = ""
        elif has_observed_effect:
            # Keep the last confirmed write baseline; do not clear uncertainty.
            lineage.unconfirmed = True
            lineage.unconfirmed_reason = "latest write effect not fully observed"
        # Prioritize columns actually written in this session. The current
        # annotation source is added separately when constructing the probe.
        obs_keys = list(diff.added_keys.get(f"{name}:obs", []))
        obs_keys.extend(key[4:] for key in diff.changed_keys.get(name, [])
                        if key.startswith("obs:"))
        if obs_keys:
            previous = list(journal.cluster_columns.get(name) or [])
            journal.cluster_columns[name] = list(
                dict.fromkeys(obs_keys + previous)
            )


def mark_run_start_uncertainty(state: Any, probe: ProbeOutcome) -> None:
    journal = getattr(state, "analysis_journal", None)
    if journal is None:
        return
    objects = _objects(probe.probe) if probe.ok else {}
    inventory_complete = bool(probe.ok and probe.probe.get("complete"))
    for name, lineage in journal.objects.items():
        if not lineage.last_fingerprint:
            continue
        if not probe.ok:
            lineage.unconfirmed = True
            lineage.unconfirmed_reason = "probe unavailable"
            continue
        current = objects.get(name)
        if current is None:
            if inventory_complete:
                lineage.unconfirmed = True
                lineage.unconfirmed_reason = "last written object not observed"
            else:
                lineage.unconfirmed = True
                lineage.unconfirmed_reason = "probe partial"
            continue
        if not current.get("complete"):
            lineage.unconfirmed = True
            lineage.unconfirmed_reason = "probe partial"
            continue
        current_fp = _fingerprint(current)
        if current_fp.digest != lineage.last_fingerprint.digest:
            lineage.unconfirmed = True
            lineage.unconfirmed_reason = (
                "kernel state changed without a recorded write"
            )
        else:
            lineage.unconfirmed = False
            lineage.unconfirmed_reason = ""
