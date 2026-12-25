"""Helpers for confirmed annotation partitions kept across annotation gates.

A session can annotate more than one AnnData partition (for example a control
library and a knockout library).  ``annotation_state`` is the active/current
gate; archived confirmations live in ``annotation_history``.  Report and prompt
consumers read every partition, while a repeated call for the same partition
reuses its confirmed result.
"""
from __future__ import annotations

from typing import Any, List, Optional, Tuple

from backend.models.schema_parts.session import AnnotationConfirmationState


def _get(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def annotation_partition_digest(annotation: Any) -> Optional[str]:
    source = _get(annotation, "annotation_source", None) or {}
    digest = _get(source, "partition_digest", None)
    return str(digest) if digest else None


def annotation_partition_label(annotation: Any) -> str:
    source = _get(annotation, "annotation_source", None) or {}
    for key in ("var", "adata_var", "object", "name", "preparation_id"):
        value = _get(source, key, None)
        if value:
            return str(value)
    digest = annotation_partition_digest(annotation)
    return f"partition {digest[:8]}" if digest else ""


def annotation_states(state: Any) -> List[AnnotationConfirmationState]:
    """All known annotation partitions, archived first and active last."""
    history = _get(state, "annotation_history", None) or []
    current = _get(state, "annotation_state", None)
    return [*list(history), *([current] if current is not None else [])]


def labeled_partitions(
    state: Any, *, confirmed_only: bool = False, require_clusters: bool = True,
) -> List[Tuple[str, AnnotationConfirmationState]]:
    """Annotation partitions, with display labels.

    By default a partition needs at least one cluster annotation (archived
    history first, active last); empty entries are skipped.
    ``require_clusters=False`` includes partitions without cluster rows, which
    keeps the legacy partition count and labels for callers such as the
    interaction annotation record.  Each ``(label, annotation)`` pair uses the
    partition's own label, falling back to ``partition N`` (1-based among the
    returned entries).  ``confirmed_only`` additionally requires ``confirmed``
    (interaction records only show confirmed partitions).
    """
    partitions = [
        ann
        for ann in annotation_states(state)
        if (not require_clusters or _get(ann, "cluster_annotations", None))
        and (not confirmed_only or bool(_get(ann, "confirmed", False)))
    ]
    return [
        (
            annotation_partition_label(ann) or f"partition {index + 1}",
            ann,
        )
        for index, ann in enumerate(partitions)
    ]


def confirmed_annotation_for(
    state: Any, partition_digest: Optional[str],
) -> Optional[AnnotationConfirmationState]:
    """Return a confirmed annotation for ``partition_digest``.

    Current comes first, then archived history newest-first.  A missing digest
    only matches the active confirmation (legacy callers without partition
    metadata keep their old cache-hit behavior).
    """
    current = _get(state, "annotation_state", None)
    if current is not None and bool(_get(current, "confirmed", False)):
        if partition_digest is None or annotation_partition_digest(current) == partition_digest:
            return current
    if partition_digest is None:
        return None
    for ann in reversed(list(_get(state, "annotation_history", None) or [])):
        if bool(_get(ann, "confirmed", False)) and annotation_partition_digest(ann) == partition_digest:
            return ann
    return None


def archive_annotation_state(state: Any, annotation: Any = None) -> bool:
    """Keep a confirmed active partition in history (idempotent by digest)."""
    ann = annotation if annotation is not None else _get(state, "annotation_state", None)
    if ann is None or not bool(_get(ann, "confirmed", False)):
        return False
    history = list(_get(state, "annotation_history", None) or [])
    digest = annotation_partition_digest(ann)
    if digest:
        history = [entry for entry in history if annotation_partition_digest(entry) != digest]
    # Do not store the same live object twice when the caller hands one in.
    history = [entry for entry in history if entry is not ann]
    history.append(ann)
    if isinstance(state, dict):
        state["annotation_history"] = history
    else:
        setattr(state, "annotation_history", history)
    return True


def prepare_annotation_partition(
    state: Any, annotation_source: Optional[dict],
) -> Optional[AnnotationConfirmationState]:
    """Resolve a confirmed partition before beginning annotation.

    Returns the confirmation to reuse (current or historical), or ``None`` when
    a new gate must run.  Starting a new partition archives the active
    confirmation and clears ``annotation_state`` so the normal gate opens.
    """
    if annotation_source is None:
        current = _get(state, "annotation_state", None)
        return current if current is not None and bool(_get(current, "confirmed", False)) else None
    digest = _get(annotation_source, "partition_digest", None)
    matched = confirmed_annotation_for(state, str(digest) if digest else None)
    if matched is not None:
        return matched
    current = _get(state, "annotation_state", None)
    if current is not None and bool(_get(current, "confirmed", False)):
        archive_annotation_state(state, current)
        if isinstance(state, dict):
            state["annotation_state"] = None
        else:
            setattr(state, "annotation_state", None)
    return None
