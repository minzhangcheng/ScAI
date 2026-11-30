"""Design-map construction and host verification.

Design maps are technical observations. They bind sample labels to real
TreatmentGroup IDs and never set a scientific status.
"""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json
from typing import Any, Dict, Iterable, List, Optional, Tuple

from ...models.schema_parts.working_memory import DesignMap, DesignObservation
from ...services.sample_design import canonical_modality
from .lineage import build_probe_spec, managed_names_for, map_id_for_value
from .probe import ProbeOutcome, probe_kernel

MAX_EVIDENCE = 500

def _group_by_name(state: Any) -> Dict[str, Any]:
    return {str(getattr(g, "name", "")): g for g in (getattr(state, "treatment_groups", None) or [])}


def _group_by_id(state: Any) -> Dict[str, Any]:
    return {str(getattr(g, "id", "")): g for g in (getattr(state, "treatment_groups", None) or [])}


def specimen_token(group: Any, sample_number: int) -> str:
    """Stable host token for one distinct uploaded specimen.

    Multiple files with the same ``(group_id, sample_number)`` intentionally
    share this token; format duplicates are not biological replicates.
    """
    return f"__scai_specimen__:{getattr(group, 'id', '')}:{int(sample_number)}"


def host_specimen_bindings(state: Any, data_type: str) -> Optional[Dict[str, str]]:
    """Return specimen-token -> TreatmentGroup.id for one sequencing modality.

    ``None`` means DataFile metadata cannot establish exact specimen identity.
    """
    modality = canonical_modality("sequencing", data_type)
    files = [
        f for f in (getattr(state, "data_files", None) or [])
        if getattr(f, "section", "") == "sequencing"
        and canonical_modality("sequencing", getattr(f, "data_type", "")) == modality
    ]
    if not files:
        return None
    by_id = _group_by_id(state)
    bindings: Dict[str, str] = {}
    for data_file in files:
        group_id = getattr(data_file, "group_id", None)
        number = getattr(data_file, "sample_number", None)
        if group_id is None or number is None or str(group_id) not in by_id:
            return None
        token = specimen_token(by_id[str(group_id)], int(number))
        previous = bindings.get(token)
        if previous is not None and previous != str(group_id):
            return None
        bindings[token] = str(group_id)
    return bindings


def _parse_sample_key(raw: Any) -> Optional[Dict[str, str]]:
    if not isinstance(raw, dict):
        return None
    kind = str(raw.get("kind") or "").strip()
    value = str(raw.get("value") or "").strip()
    if kind not in {"obs_column", "barcode_suffix", "matrix_axis"} or not value:
        return None
    if kind == "matrix_axis":
        axis = value.lower()
        if axis not in {"rows", "columns"}:
            return None
        value = axis
    return {"kind": kind, "value": value}


def _method_contradiction(method: str, sample_key: Dict[str, str]) -> bool:
    method = str(method or "").strip()
    kind = sample_key["kind"]
    value = sample_key["value"]
    if method.startswith("obs_column:"):
        return kind != "obs_column" or method.split(":", 1)[1].strip() != value
    if method == "barcode_suffix":
        return kind != "barcode_suffix"
    if method == "matrix_columns":
        return kind != "matrix_axis" or value != "columns"
    return False


def build_design_maps(
    state: Any,
    raw_entries: Iterable[Any],
    accepted_records: Iterable[Any],
    objects: Iterable[str],
) -> List[DesignMap]:
    """Build maps from one accepted registration payload."""
    records = list(accepted_records or [])
    object_names = {str(item) for item in (objects or []) if str(item)}
    by_name = _group_by_name(state)
    by_data_type: Dict[str, List[Any]] = defaultdict(list)
    for record in records:
        by_data_type[str(getattr(record, "data_type", ""))].append(record)

    # Any undetermined record leaves the whole modality without a map.
    undetermined_types = {
        str(getattr(record, "data_type", ""))
        for record in records
        if int(getattr(record, "detected_count", 0) or 0) < 1
        or str(getattr(record, "method", "")).strip() == "undetermined"
    }

    merged: Dict[Tuple[str, str, str, str, str], DesignMap] = {}
    conflicts: Dict[Tuple[str, str, str, str, str], bool] = {}
    for raw in raw_entries or []:
        if not isinstance(raw, dict):
            continue
        group_name = str(raw.get("group_name") or "").strip()
        group = by_name.get(group_name)
        if group_name and group is None:
            continue
        data_type = str(raw.get("data_type") or "").strip()
        if not data_type or data_type in undetermined_types:
            continue
        try:
            detected = max(0, int(raw.get("detected_count", 0) or 0))
        except (TypeError, ValueError):
            detected = 0
        if detected < 1 or str(raw.get("method") or "").strip() == "undetermined":
            continue
        sample_key = _parse_sample_key(raw.get("sample_key"))
        sample_to_group_raw = raw.get("sample_to_group")
        object_name = str(raw.get("object_name") or "").strip()
        if sample_key is None or not isinstance(sample_to_group_raw, dict) or not object_name:
            continue
        if object_name not in object_names:
            continue
        sample_map: Dict[str, str] = {}
        invalid = False
        for sample, mapped_group_name in sample_to_group_raw.items():
            sample_text = str(sample or "").strip()
            mapped_name = str(mapped_group_name or "").strip()
            mapped_group = by_name.get(mapped_name)
            if not sample_text or mapped_group is None:
                invalid = True
                break
            existing = sample_map.get(sample_text)
            if existing is not None and existing != str(mapped_group.id):
                invalid = True
                break
            sample_map[sample_text] = str(mapped_group.id)
        if invalid or not sample_map:
            continue
        group_key = str(raw.get("group_key") or "").strip() or None
        key = (data_type, object_name, sample_key["kind"], sample_key["value"], group_key or "")
        current = merged.get(key)
        method = str(raw.get("method") or "")
        contradiction = method and _method_contradiction(method, sample_key)
        if current is None:
            merged[key] = DesignMap(
                data_type=data_type,
                object_name=object_name,
                sample_key=sample_key,
                sample_to_group=sample_map,
                group_key=group_key,
                contributing_group_ids=(
                    [str(group.id)] if group is not None else []
                ),
                source="profiling",
                verified=False,
                construction_conflict=bool(contradiction),
                construction_reason=(
                    "sample_key contradicts registered method " + method
                    if contradiction else ""
                ),
                evidence=(
                    "sample_key contradicts registered method " + method
                    if contradiction else ""
                ),
            )
            conflicts[key] = bool(contradiction)
        else:
            if group is not None:
                current.contributing_group_ids = sorted(
                    set(current.contributing_group_ids) | {str(group.id)}
                )
            for sample, group_id in sample_map.items():
                old = current.sample_to_group.get(sample)
                if old is not None and old != group_id:
                    conflicts[key] = True
                    current.construction_conflict = True
                    current.construction_reason = "conflicting sample mappings"
                    current.evidence = "conflicting sample mappings"
                else:
                    current.sample_to_group[sample] = group_id
            if contradiction:
                conflicts[key] = True
                current.construction_conflict = True
                current.construction_reason = "sample_key contradicts registered method"
                current.evidence = "sample_key contradicts registered method"

    maps = list(merged.values())
    for key, item in merged.items():
        contributing = set(item.contributing_group_ids)
        bindings = host_specimen_bindings(state, item.data_type) or {}
        expected = {
            token: group_id
            for token, group_id in bindings.items()
            if group_id in contributing
        }
        exact_upload = bool(expected) and item.sample_to_group == expected
        recognized_tokens = set(item.sample_to_group) & set(bindings)
        if exact_upload:
            item.source = "upload_records"
        elif recognized_tokens and item.sample_to_group != expected:
            item.construction_conflict = True
            item.construction_reason = (
                "recognized host specimen tokens conflict with upload bindings"
            )
            item.evidence = item.construction_reason
        if conflicts.get(key):
            item.verified = False
            if not item.evidence:
                item.evidence = "conflicting design mapping"
    # No fixed-count eviction of accepted mappings. A cap only limits one
    # probe spec; larger accepted designs remain in state and are disclosed.
    return maps


def upsert_design_maps(state: Any, maps: Iterable[DesignMap]) -> None:
    existing = list(getattr(state, "design_maps", None) or [])
    by_key = {
        (
            item.data_type, item.object_name,
            str((item.sample_key or {}).get("kind") or ""),
            str((item.sample_key or {}).get("value") or ""),
            item.group_key or "",
        ): item
        for item in existing
    }
    for item in maps:
        key = (
            item.data_type, item.object_name,
            str((item.sample_key or {}).get("kind") or ""),
            str((item.sample_key or {}).get("value") or ""),
            item.group_key or "",
        )
        by_key[key] = item
    state.design_maps = list(by_key.values())


def _bounded_evidence(text: str) -> str:
    return str(text or "")[:MAX_EVIDENCE]


async def verify_design_maps(
    state: Any,
    records: Iterable[Any],
    maps: Iterable[DesignMap],
    sandbox: Any,
) -> List[DesignMap]:
    maps = list(maps or [])
    if not maps:
        return maps
    spec = build_probe_spec(
        state, maps=maps, managed_names=managed_names_for(sandbox),
    )
    outcome = await probe_kernel(sandbox, spec)
    if not outcome.ok:
        for item in maps:
            item.verified = False
            item.evidence = _bounded_evidence(
                "verification unavailable: kernel probe failed"
            )
        return maps
    by_group_id = _group_by_id(state)
    records_by_type: Dict[str, List[Any]] = defaultdict(list)
    for record in records or []:
        records_by_type[str(getattr(record, "data_type", ""))].append(record)
    views_by_map: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for view in outcome.probe.get("design_views") or []:
        if isinstance(view, dict):
            views_by_map[str(view.get("map_id") or "")].append(view)
    for item in maps:
        if item.construction_conflict:
            item.verified = False
            item.evidence = _bounded_evidence(
                item.construction_reason or "construction conflict"
            )
            continue
        if not outcome.complete:
            item.verified = False
            item.evidence = _bounded_evidence(
                "verification partial: kernel probe was incomplete"
            )
            continue
        map_id = map_id_for_value({
            "data_type": item.data_type,
            "object_name": item.object_name,
            "sample_key": item.sample_key,
            "group_key": item.group_key,
        })
        views = views_by_map.get(map_id) or []
        if not views:
            item.verified = False
            item.evidence = _bounded_evidence("map not measurable in the kernel")
            continue
        view = next(
            (
                v for v in views
                if v.get("measurable") and v.get("samples")
                and v.get("matched_by") == "named_object"
                and str(v.get("object_name") or "") == item.object_name
            ),
            None,
        )
        if view is None:
            item.verified = False
            item.evidence = _bounded_evidence("sample key not measurable")
            continue
        if view.get("complete") is False:
            item.verified = False
            item.evidence = _bounded_evidence(
                "verification partial: sample view was truncated"
            )
            continue
        observed = {str(k): int(v or 0) for k, v in (view.get("samples") or {}).items()}
        if not observed:
            item.verified = False
            item.evidence = _bounded_evidence("no samples observed")
            continue
        mapped = {str(k): str(v) for k, v in item.sample_to_group.items()}
        missing = sorted(set(observed) - set(mapped))
        absent = sorted(set(mapped) - set(observed))
        if missing or absent:
            item.verified = False
            item.evidence = _bounded_evidence(
                f"observed/mapped samples differ: missing={missing[:3]}, absent={absent[:3]}"
            )
            continue
        group_samples: Dict[str, int] = defaultdict(int)
        for sample in observed:
            group_id = mapped[sample]
            if group_id not in by_group_id:
                item.verified = False
                item.evidence = _bounded_evidence("mapped group id is not a TreatmentGroup")
                break
            group_samples[group_id] += 1
        else:
            contributing_ids = set(item.contributing_group_ids) or set(mapped.values())
            modality_records = [
                record for record in records_by_type.get(item.data_type, [])
                if str(getattr(record, "group_id", "") or "") in contributing_ids
            ]
            record_groups = {
                str(getattr(record, "group_id", "") or "")
                for record in modality_records
                if getattr(record, "group_id", None)
            }
            if record_groups != contributing_ids or set(group_samples) != contributing_ids:
                item.verified = False
                item.evidence = _bounded_evidence(
                    "observed group set does not equal this map's contributing groups"
                )
                continue
            contributing = modality_records
            counts_ok = True
            for record in contributing:
                group_id = str(getattr(record, "group_id", ""))
                if int(getattr(record, "detected_count", 0) or 0) != group_samples[group_id]:
                    counts_ok = False
                    break
            if not counts_ok:
                item.verified = False
                item.evidence = _bounded_evidence(
                    "observed samples per group do not reproduce detected_count"
                )
                continue
            # Upload provenance requires exact host specimen tokens.
            if item.source == "upload_records":
                bindings = host_specimen_bindings(state, item.data_type) or {}
                expected = {
                    token: group_id
                    for token, group_id in bindings.items()
                    if group_id in contributing_ids
                }
                if mapped != expected:
                    item.verified = False
                    item.evidence = _bounded_evidence(
                        "observed specimen tokens do not exactly match this object's host upload bindings"
                    )
                    continue
            # Group-key consistency: every sample has one observed group label
            # which binds to the same TreatmentGroup id as sample_to_group.
            if item.group_key:
                sample_groups = dict(view.get("sample_groups") or {})
                group_name_to_id = {
                    str(getattr(g, "name", "")): str(getattr(g, "id", ""))
                    for g in (getattr(state, "treatment_groups", None) or [])
                }
                consistent = True
                for sample, group_id in mapped.items():
                    labels = list(sample_groups.get(sample) or [])
                    if len(labels) != 1:
                        consistent = False
                        break
                    if group_name_to_id.get(str(labels[0])) != str(group_id):
                        consistent = False
                        break
                if not consistent:
                    item.verified = False
                    item.evidence = _bounded_evidence(
                        "group_key does not agree with sample_to_group"
                    )
                    continue
            item.verified = True
            item.evidence = _bounded_evidence(
                f"host probe reproduced {len(observed)} samples across "
                f"{len(group_samples)} group(s)"
            )
    return maps


def _probe_payload(probe: Any) -> Dict[str, Any]:
    if probe is None:
        return {}
    nested = getattr(probe, "probe", None)
    if isinstance(nested, dict):
        return nested
    return probe if isinstance(probe, dict) else {}


def _views_by_identity(payload: Any) -> Dict[tuple[str, str], Dict[str, Any]]:
    payload = _probe_payload(payload)
    views: Dict[tuple[str, str], Dict[str, Any]] = {}
    candidates = list(payload.get("design_views") or [])
    for obj in payload.get("objects") or []:
        if isinstance(obj, dict):
            object_name = str(obj.get("name") or obj.get("object_name") or "")
            for view in obj.get("design_views") or []:
                if isinstance(view, dict):
                    candidates.append({**view, "object_name": object_name})
    for view in candidates:
        if not isinstance(view, dict):
            continue
        map_id = str(view.get("map_id") or "")
        object_name = str(view.get("object_name") or "")
        if not map_id:
            continue
        key = (map_id, object_name)
        current = views.get(key)
        if current is None or (
            str(view.get("matched_by") or "") == "named_object"
            and str(current.get("matched_by") or "") != "named_object"
        ):
            views[key] = view
    return views


def _group_label_to_id(state: Any) -> Dict[str, str]:
    return {
        str(getattr(group, "name", "")): str(getattr(group, "id", ""))
        for group in (getattr(state, "treatment_groups", None) or [])
    }


def _sample_groups(
    view: Dict[str, Any],
    design_map: DesignMap,
    labels_to_ids: Dict[str, str],
) -> Dict[str, str]:
    observed = view.get("sample_groups") if isinstance(view, dict) else {}
    result: Dict[str, str] = {}
    for sample in (view.get("samples") or {}):
        labels = list((observed or {}).get(sample) or [])
        if len(labels) == 1 and str(labels[0]) in labels_to_ids:
            result[str(sample)] = labels_to_ids[str(labels[0])]
        elif not labels and str(sample) in (design_map.sample_to_group or {}):
            result[str(sample)] = str(design_map.sample_to_group[str(sample)])
    return result


def _cell_loss(
    before: Dict[str, int],
    after: Dict[str, int],
) -> tuple[Dict[str, float], List[str]]:
    fractions: Dict[str, float] = {}
    over_half: List[str] = []
    for sample, before_count in before.items():
        if sample not in after or int(before_count or 0) <= 0:
            continue
        loss = 1.0 - (float(after[sample]) / float(before_count))
        fractions[sample] = round(max(0.0, min(1.0, loss)), 6)
        if loss > 0.5:
            over_half.append(sample)
    return fractions, over_half


def compute_design_observation(
    maps: Iterable[DesignMap],
    before: Any,
    after: Any,
    *,
    state: Any = None,
) -> List[DesignObservation]:
    """Compare per-map design views from the executor's two kernel probes."""
    before_views = _views_by_identity(before)
    after_views = _views_by_identity(after)
    labels_to_ids = _group_label_to_id(state) if state is not None else {}
    observations: List[DesignObservation] = []
    for design_map in maps or []:
        data_type = str(getattr(design_map, "data_type", "") or "")
        object_name = str(getattr(design_map, "object_name", "") or "")
        map_id = map_id_for_value({
            "data_type": data_type,
            "object_name": object_name,
            "sample_key": getattr(design_map, "sample_key", None) or {},
            "group_key": getattr(design_map, "group_key", None),
        })
        before_view = before_views.get((map_id, object_name), {})
        after_view = after_views.get((map_id, object_name), {})
        view = after_view or before_view
        matched_by = str(view.get("matched_by") or "")
        measurable = bool(view.get("measurable") and (before_view or after_view))
        complete = bool(measurable and view.get("complete", True) is not False)
        truncated = bool(not complete)
        omitted_samples = int(view.get("omitted_samples") or 0)
        if not measurable:
            if matched_by == "named_object":
                not_measurable_reason = (
                    "the object no longer carries the registered sample key"
                )
            elif not view:
                not_measurable_reason = "no design view was returned for this map"
            else:
                not_measurable_reason = str(
                    view.get("error") or "sample key is not measurable"
                )
        elif not complete:
            not_measurable_reason = "design view is incomplete or truncated"
        else:
            not_measurable_reason = ""
        before_counts = {
            str(sample): int(count or 0)
            for sample, count in ((before_view.get("samples") or {}).items())
        } if before_view.get("measurable") else {}
        after_counts = {
            str(sample): int(count or 0)
            for sample, count in ((after_view.get("samples") or {}).items())
        } if after_view.get("measurable") else {}
        before_groups = (
            _sample_groups(before_view, design_map, labels_to_ids)
            if before_view.get("measurable") else {}
        )
        after_groups = (
            _sample_groups(after_view, design_map, labels_to_ids)
            if after_view.get("measurable") else {}
        )
        sample_key = getattr(design_map, "sample_key", None) or {}
        observation = DesignObservation(
            map_id=map_id,
            object_name=object_name,
            data_type=data_type,
            map_verified=bool(getattr(design_map, "verified", False)),
            construction_conflict=bool(
                getattr(design_map, "construction_conflict", False)
            ),
            contributing_group_ids=list(
                getattr(design_map, "contributing_group_ids", None) or []
            ),
            matched_by=matched_by,
            measurable=measurable,
            complete=complete,
            truncated=truncated,
            omitted_samples=omitted_samples,
            sample_key_kind=str(sample_key.get("kind") or ""),
            sample_key_value=str(sample_key.get("value") or ""),
            samples_before=sorted(before_counts),
            samples_after=sorted(after_counts),
            sample_to_group_before=before_groups,
            sample_to_group_after=after_groups,
            not_measurable_reason=not_measurable_reason,
        )
        if measurable:
            observation.samples_added = sorted(
                set(after_counts) - set(before_counts)
            )
            observation.samples_removed = sorted(
                set(before_counts) - set(after_counts)
            )
            for sample, group_id in after_groups.items():
                before_group = before_groups.get(sample)
                if before_group is not None and before_group != group_id:
                    observation.samples_moved[sample] = group_id
            before_group_ids = set(before_groups.values())
            after_group_ids = set(after_groups.values())
            if before_group_ids != after_group_ids:
                for group_id in sorted(before_group_ids - after_group_ids):
                    observation.group_changes.append(f"removed:{group_id}")
                for group_id in sorted(after_group_ids - before_group_ids):
                    observation.group_changes.append(f"added:{group_id}")
            observation.cell_counts_before = dict(before_counts)
            observation.cell_counts_after = dict(after_counts)
            (
                observation.cell_loss_fraction,
                observation.over_half_loss_samples,
            ) = _cell_loss(before_counts, after_counts)
        observations.append(observation)
    return observations


def aggregate_design_observations(
    observations: Iterable[DesignObservation],
) -> List[DesignObservation]:
    """Compose per-execution observations for one batch without merging objects."""
    groups: Dict[tuple[str, str], List[DesignObservation]] = defaultdict(list)
    for observation in observations or []:
        groups[(observation.map_id, observation.object_name)].append(observation)
    result: List[DesignObservation] = []
    for items in groups.values():
        measurable = [item for item in items if item.measurable]
        if not measurable:
            result.append(items[-1].model_copy(deep=True))
            continue
        first = measurable[0]
        last = measurable[-1]
        merged = last.model_copy(deep=True)
        merged.map_verified = all(item.map_verified for item in measurable)
        merged.construction_conflict = any(item.construction_conflict for item in measurable)
        merged.samples_before = list(first.samples_before)
        merged.cell_counts_before = dict(first.cell_counts_before)
        merged.sample_to_group_before = dict(first.sample_to_group_before)
        merged.complete = all(item.complete for item in measurable)
        merged.truncated = not merged.complete or any(
            item.truncated for item in measurable
        )
        merged.omitted_samples = sum(item.omitted_samples for item in measurable)
        merged.samples_added = sorted(
            set(last.samples_after) - set(first.samples_before)
        )
        merged.samples_removed = sorted(
            set(first.samples_before) - set(last.samples_after)
        )
        merged.samples_moved = {}
        for sample, group_id in last.sample_to_group_after.items():
            before_group = first.sample_to_group_before.get(sample)
            if before_group is not None and before_group != group_id:
                merged.samples_moved[sample] = group_id
        before_groups = set(first.sample_to_group_before.values())
        after_groups = set(last.sample_to_group_after.values())
        changes: List[str] = []
        for group_id in sorted(before_groups - after_groups):
            changes.append(f"removed:{group_id}")
        for group_id in sorted(after_groups - before_groups):
            changes.append(f"added:{group_id}")
        merged.group_changes = changes
        merged.cell_loss_fraction, merged.over_half_loss_samples = _cell_loss(
            first.cell_counts_before, last.cell_counts_after,
        )
        result.append(merged)
    return result


def design_observation_trigger(
    state: Any,
    declaration: Any,
    observations: Iterable[DesignObservation],
    *,
    accepted_design: Optional[Dict[str, Any]] = None,
    mandate: Any = None,
    stage: str = "",
    lineage_id: str = "",
    mandate_version: Optional[int] = None,
) -> Dict[str, Any]:
    from ...services.cohort_design import design_change_trigger

    observations = list(observations)
    aggregated = aggregate_design_observations(observations)
    return design_change_trigger(
        state,
        declaration,
        aggregated,
        consent_observations=observations,
        mandate=mandate,
        accepted_design=accepted_design,
        stage=stage,
        lineage_id=lineage_id,
        mandate_version=mandate_version,
    )
