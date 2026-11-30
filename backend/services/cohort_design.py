"""Cohort-declaration validation, mandate authorization and design triggers."""
from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from typing import Any, Dict, Iterable, List, Optional, Tuple

from backend.models.schema_parts.cohort import (
    CohortDeclaration,
    CohortDeclarationDraft,
)


def _text(value: Any) -> str:
    return " ".join(str(value or "").split())


def normalize_regrouping(value: Any) -> str:
    return _text(value).casefold()


def known_group_ids(state: Any) -> Dict[str, str]:
    return {
        _text(getattr(group, "name", "")).casefold(): str(getattr(group, "id", ""))
        for group in (getattr(state, "treatment_groups", None) or [])
        if str(getattr(group, "id", "") or "")
    }


def normalize_group_refs(state: Any, values: Iterable[Any]) -> Tuple[List[str], List[str]]:
    """Return normalized ids and refs that do not resolve to a group."""
    by_name = known_group_ids(state)
    ids = {str(getattr(g, "id", "")) for g in (getattr(state, "treatment_groups", None) or [])}
    normalized: List[str] = []
    unknown: List[str] = []
    for value in values or []:
        text = _text(value)
        if not text:
            continue
        group_id = text if text in ids else by_name.get(text.casefold())
        if not group_id:
            unknown.append(text)
            continue
        if group_id not in normalized:
            normalized.append(group_id)
    return normalized, unknown


def _digest(value: Any) -> str:
    data = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def design_map_identity(design_map) -> dict:
    pairs = sorted(design_map.sample_to_group.items())
    return {
        "data_type": design_map.data_type,
        "object_name": design_map.object_name,
        "sample_key": dict(design_map.sample_key),
        "group_key": design_map.group_key,
        "label_digest": _digest([name for name, _ in pairs]),
        "content_digest": _digest(pairs),
    }


def planning_label_source(state, selection=None, *, preparation_id=None) -> dict:
    """Bind a plan selector to the object recorded by the execution host."""
    from backend.models.schema_parts.adata_checkpoints import AdataSourceSelection
    from .adata_checkpoints.selection import selection_signature
    from .lineage_visibility import current_lineage_id
    from .sample_design import samples_per_group_by_modality

    selection = selection or AdataSourceSelection()
    lineage = current_lineage_id(state)
    signature = selection_signature(selection)
    runtime = (state.sandbox_state or {}).get("resolved_adata_source_context_v1") or {}
    same_runtime = (
        runtime.get("lineage_id") == lineage and runtime.get("mode") == selection.mode
        and runtime.get("source_selection_signature") == signature
    )
    name = None
    if selection.mode == "current":
        # A registered verified design can describe the conventional object
        # even when it is not loaded. Only the separate probe reports liveness.
        name = (runtime.get("active_adata_var") if same_runtime else None) or "adata"
    elif selection.mode in {"live_binding", "promote_live"}:
        binding = next((
            item for item in state.adata_live_bindings
            if item.binding_id == selection.live_binding_id and item.session_lineage_id == lineage
            and item.status == "registered"
        ), None)
        if binding is not None:
            name = binding.name
    else:
        # A checkpoint id alone does not identify a design map. Only its
        # selected preparation, or the corresponding active runtime, does.
        if not preparation_id and same_runtime:
            preparation_id = runtime.get("active_source_preparation_id") or runtime.get("preparation_id")
        preparation = next((
            item for item in state.adata_source_preparations
            if item.preparation_id == preparation_id and item.session_lineage_id == lineage
            and item.selection == selection and item.status in {"applied_warm", "durable"}
        ), None)
        if preparation is not None:
            name = "adata" if selection.mode == "checkpoint_branch" else preparation.binding_name
    modalities = sorted(samples_per_group_by_modality(state))
    return {
        "selection": selection.model_dump(mode="json"), "selection_signature": signature,
        "mode": selection.mode, "object_name": name or "", "modalities": modalities,
        "resolved": bool(name),
    }


def label_source_for_plan(state, plan) -> dict:
    return planning_label_source(
        state, getattr(plan, "adata_source", None),
        preparation_id=getattr(plan, "adata_source_preparation_id", None),
    )


def _label_source(state, source) -> dict:
    from .sample_design import canonical_modality

    if source is None or not isinstance(source, Mapping):
        return planning_label_source(state, source)
    # The planner and binder pass the frozen descriptor. The explicit
    # object/data_type pair is also supported for callers selecting one assay.
    if "resolved" in source:
        return dict(source)
    name = str(source.get("object_name") or "")
    modality = canonical_modality("sequencing", str(source.get("data_type") or ""))
    return {"object_name": name, "modalities": [modality], "resolved": bool(name and modality != "unknown")}


def design_map_applies_to_source(state, source, design_map) -> bool:
    from .sample_design import canonical_modality

    scope = _label_source(state, source)
    modality = canonical_modality("sequencing", design_map.data_type)
    return bool(
        scope["resolved"] and design_map.object_name == scope["object_name"]
        and modality != "unknown" and modality in scope["modalities"]
    )


def sample_label_universe(state, source=None) -> dict:
    """Return the verified label set, or why the selected source cannot verify it."""
    from .sample_design import canonical_modality

    source = _label_source(state, source)
    matches = [
        item for item in state.design_maps
        if item.verified and item.sample_to_group and design_map_applies_to_source(state, source, item)
    ]
    maps = sorted((design_map_identity(item) for item in matches), key=lambda item: json.dumps(item, sort_keys=True))
    assayed = {canonical_modality("sequencing", item.data_type) for item in matches}
    digests = {item["label_digest"] for item in maps}
    if not source["resolved"]:
        verified = None
    elif not matches:
        verified = False
    elif len(digests) != 1 or len(assayed) != 1:
        verified = None
    else:
        verified = True
    return {
        "verified": verified, "source": source, "maps": maps,
        "conflicts": maps if verified is None else [],
        "labels": sorted(matches[0].sample_to_group) if verified else None,
        "label_digest": maps[0]["label_digest"] if verified else None,
    }


def labels_basis_changed(snapshot, universe) -> Optional[bool]:
    if not isinstance(snapshot, Mapping):
        return None
    previous = snapshot.get("source") or {}
    keys = ("selection_signature", "object_name", "resolved")
    return (any(previous.get(key) != universe["source"].get(key) for key in keys)
            or snapshot.get("maps") != universe["maps"]
            or snapshot.get("verified") != universe["verified"])


def normalize_sample_refs(
    state: Any,
    values: Iterable[Any],
    *,
    universe: Optional[Mapping[str, Any]] = None,
) -> Tuple[List[str], List[str]]:
    normalized: List[str] = []
    unknown: List[str] = []
    effective = universe if universe is not None else sample_label_universe(state)
    verified = effective.get("verified") is True
    labels = effective.get("labels") if verified else None
    known = {str(label) for label in (labels or [])}
    for value in values or []:
        text = str(value or "").strip()
        if not text:
            continue
        if known and text not in known:
            unknown.append(text)
            continue
        if text not in normalized:
            normalized.append(text)
    return normalized, unknown


def validate_declaration(
    state: Any,
    plan: Any,
    raw: Any,
    *,
    universe: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Validate and normalize one declaration draft for a host plan.

    Returns a plain technical payload.  A caller is responsible for binding the
    host plan identity and persisting exactly one declaration.
    """
    if raw is None:
        raise ValueError("a cohort declaration is required for every plan version")
    if isinstance(raw, CohortDeclaration):
        draft = CohortDeclarationDraft(
            scope=raw.scope,
            excluded_samples=list(raw.excluded_samples),
            excluded_groups=list(raw.excluded_groups),
            regrouping=raw.regrouping,
            subset_rule=raw.subset_rule,
        )
    elif isinstance(raw, CohortDeclarationDraft):
        draft = raw
    elif isinstance(raw, dict):
        if raw.get("plan_id") not in (None, "") or raw.get("plan_version") not in (None, ""):
            raise ValueError(
                "the model does not author plan identity on a cohort declaration"
            )
        draft = CohortDeclarationDraft.model_validate(raw)
    else:
        raise ValueError("cohort declaration has an unsupported shape")

    if universe is None:
        universe = sample_label_universe(
            state, label_source_for_plan(state, plan),
        )
    excluded_samples, unknown_samples = normalize_sample_refs(
        state, draft.excluded_samples, universe=universe,
    )
    excluded_groups, unknown_groups = normalize_group_refs(
        state, draft.excluded_groups,
    )
    if unknown_samples:
        raise ValueError(
            "cohort declaration names unknown samples: "
            + ", ".join(unknown_samples[:8])
        )
    if unknown_groups:
        raise ValueError(
            "cohort declaration names unknown groups: "
            + ", ".join(unknown_groups[:8])
        )
    if draft.scope == "full" and (excluded_samples or excluded_groups or draft.regrouping):
        raise ValueError(
            "a full-scope declaration cannot exclude or regroup the cohort"
        )
    if (
        draft.scope == "subset"
        and not (excluded_samples or excluded_groups or draft.regrouping or draft.subset_rule)
    ):
        raise ValueError(
            "a subset declaration must name exclusions, regrouping or a subset rule"
        )
    return {
        "scope": draft.scope,
        "excluded_samples": excluded_samples,
        "excluded_groups": excluded_groups,
        "regrouping": _text(draft.regrouping) or None,
        "subset_rule": _text(draft.subset_rule) or None,
    }


def _declaration_payload(declaration: Any) -> Dict[str, Any]:
    if isinstance(declaration, dict):
        return {
            "scope": str(declaration.get("scope") or "full"),
            "excluded_samples": sorted({
                str(value) for value in declaration.get("excluded_samples") or []
                if str(value)
            }),
            "excluded_groups": sorted({
                str(value) for value in declaration.get("excluded_groups") or []
                if str(value)
            }),
            "regrouping": _text(declaration.get("regrouping")) or None,
            "subset_rule": _text(declaration.get("subset_rule")) or None,
        }
    return {
        "scope": str(getattr(declaration, "scope", "full") or "full"),
        "excluded_samples": sorted({
            str(value) for value in getattr(declaration, "excluded_samples", None) or []
            if str(value)
        }),
        "excluded_groups": sorted({
            str(value) for value in getattr(declaration, "excluded_groups", None) or []
            if str(value)
        }),
        "regrouping": _text(getattr(declaration, "regrouping", None)) or None,
        "subset_rule": _text(getattr(declaration, "subset_rule", None)) or None,
    }


def declaration_signature(declaration: Any) -> Tuple[Any, ...]:
    payload = _declaration_payload(declaration)
    return (
        payload["scope"],
        tuple(payload["excluded_samples"]),
        tuple(payload["excluded_groups"]),
        normalize_regrouping(payload["regrouping"]),
        _text(payload["subset_rule"]).casefold(),
    )


def mandate_authorization(
    mandate: Any,
    declaration: Any,
    *,
    state: Any = None,
) -> bool:
    """Exact typed authorization.  Prose is never parsed."""
    authorization = getattr(mandate, "cohort_authorization", None)
    if authorization is None:
        return False
    allowed_samples = {
        _text(value) for value in authorization.allowed_excluded_samples or []
        if _text(value)
    }
    allowed_group_refs = [
        _text(value) for value in authorization.allowed_excluded_groups or []
        if _text(value)
    ]
    if state is not None:
        # The mandate editor accepts either ids or names; declarations are
        # normalized to ids before comparison.
        normalized_groups, _unknown = normalize_group_refs(
            state, allowed_group_refs,
        )
        allowed_groups = {str(value).casefold() for value in normalized_groups}
    else:
        allowed_groups = {
            str(value).casefold() for value in allowed_group_refs
        }
    payload = _declaration_payload(declaration)
    if not set(payload["excluded_samples"]).issubset(allowed_samples):
        return False
    if not {
        str(value).casefold() for value in payload["excluded_groups"]
    }.issubset(allowed_groups):
        return False
    regroup = normalize_regrouping(payload["regrouping"])
    if regroup and regroup not in {
        normalize_regrouping(value)
        for value in authorization.allowed_regroupings or []
        if normalize_regrouping(value)
    }:
        return False
    return True


def accepted_declaration_baseline(
    state: Any,
    *,
    stage: str,
    lineage_id: str,
    mandate_version: Optional[int] = None,
) -> Optional[CohortDeclaration]:
    """Latest user-accepted declaration scoped to this stage/lineage/mandate."""
    for declaration in reversed(getattr(state, "cohort_declarations", None) or []):
        if str(getattr(declaration, "accepted_by", "") or "") != "user":
            continue
        if mandate_version is not None and int(
            getattr(declaration, "mandate_version", 0) or 0
        ) != int(mandate_version):
            continue
        plan = None
        for candidate in [
            getattr(state, "current_plan", None),
            *(getattr(state, "plan_versions", None) or []),
        ]:
            if candidate is not None and str(candidate.id) == str(declaration.plan_id):
                plan = candidate
                break
        if plan is None:
            continue
        if str(getattr(plan, "stage", "") or "") != str(stage):
            continue
        plan_lineage = str(getattr(plan, "branch_id", None) or "main")
        if plan_lineage != str(lineage_id or "main"):
            continue
        return declaration
    return None


def evaluate_plan_cohort_trigger(
    state: Any,
    plan: Any,
    declaration: Any,
    *,
    baseline: Optional[Any] = None,
    mandate: Any = None,
) -> Optional[Dict[str, Any]]:
    """Return a cohort hard trigger, or None when the declaration is allowed."""
    if declaration is None:
        raise ValueError("a plan version without a cohort declaration cannot be approved")
    effective_mandate = mandate or getattr(state, "research_mandate", None)
    authorized = mandate_authorization(
        effective_mandate, declaration, state=state,
    )
    current = declaration_signature(declaration)
    if baseline is not None:
        previous = declaration_signature(baseline)
        sample_change = current[1] != previous[1]
        group_change = current[2] != previous[2]
        map_change = current[3] != previous[3]
    else:
        sample_change = bool(_declaration_payload(declaration)["excluded_samples"])
        group_change = bool(_declaration_payload(declaration)["excluded_groups"])
        map_change = bool(_declaration_payload(declaration)["regrouping"])
    if not (sample_change or group_change or map_change):
        return None
    if authorized:
        return None
    if baseline is not None and not (
        sample_change or group_change or map_change
    ):
        return None
    return {
        "code": "cohort_declaration",
        "detail": (
            "The plan declares a sample/group exclusion or regrouping that is "
            "not present in the captured mandate's typed cohort authorization "
            "and does not match the latest user-accepted declaration baseline."
        ),
        "declaration": _declaration_payload(declaration),
        "mandate_authorized": False,
    }


def accepted_design_baseline(
    state: Any,
    *,
    stage: str,
    lineage_id: str,
    mandate_version: Optional[int] = None,
) -> Optional[Dict[str, Any]]:
    """The latest exact user-accepted observed design for this scope."""
    for review in reversed(getattr(state, "batch_reviews", None) or []):
        if str(getattr(review, "actor", "") or "") != "user":
            continue
        consent = getattr(review, "accepted_design", None)
        if not isinstance(consent, dict):
            continue
        if str(consent.get("stage") or "") != str(stage or ""):
            continue
        if str(consent.get("lineage_id") or "main") != str(lineage_id or "main"):
            continue
        if mandate_version is not None and int(
            consent.get("mandate_version") or 0
        ) != int(mandate_version):
            continue
        return dict(consent)
    return None


def _change_matches_regrouping(regrouping: Any, change: Dict[str, Any]) -> bool:
    """Conservative host check; ambiguous semantic prose is escalated."""
    text = normalize_regrouping(regrouping)
    if not text:
        return False
    kind = str(change.get("kind") or "")
    if kind == "sample_moved":
        sample = str(change.get("sample") or "").casefold()
        group_id = str(change.get("group_id") or "").casefold()
        return bool(sample and group_id and sample in text and group_id in text)
    if kind == "group_changed":
        detail = normalize_regrouping(change.get("detail"))
        return bool(detail) and (detail in text or text in detail)
    return False


def design_change_trigger(
    state: Any,
    declaration: Any,
    observations: Iterable[Any],
    *,
    consent_observations: Optional[Iterable[Any]] = None,
    mandate: Any = None,
    accepted_design: Optional[Dict[str, Any]] = None,
    stage: str = "",
    lineage_id: str = "",
    mandate_version: Optional[int] = None,
) -> Dict[str, Any]:
    """Compare verified design observations with declaration and consent."""
    payload = _declaration_payload(declaration) if declaration is not None else {
        "scope": "full", "excluded_samples": [], "excluded_groups": [],
        "regrouping": None, "subset_rule": None,
    }
    changes: List[Dict[str, Any]] = []
    unmeasurable: List[Dict[str, Any]] = []
    referenced: set[str] = set()
    observations = list(observations or [])
    declared_samples = set(payload["excluded_samples"])
    declared_groups = set(payload["excluded_groups"])
    regroup = normalize_regrouping(payload["regrouping"])
    undeclared = []

    def record(change: Dict[str, Any], declared: bool) -> None:
        changes.append(change)
        if not declared:
            undeclared.append(change)

    for observation in observations:
        if not getattr(observation, "measurable", False):
            unmeasurable.append({
                "object_name": getattr(observation, "object_name", ""),
                "map_id": getattr(observation, "map_id", ""),
                "reason": (
                    getattr(observation, "not_measurable_reason", "")
                    or "design map is not measurable"
                ),
                "truncated": bool(getattr(observation, "truncated", False)),
                "omitted_samples": int(getattr(observation, "omitted_samples", 0) or 0),
            })
            continue
        if not getattr(observation, "complete", False):
            unmeasurable.append({
                "object_name": getattr(observation, "object_name", ""),
                "map_id": getattr(observation, "map_id", ""),
                "reason": "design view is incomplete",
                "truncated": True,
                "omitted_samples": int(getattr(observation, "omitted_samples", 0) or 0),
            })
            continue
        if not (
            getattr(observation, "map_verified", False)
            and not getattr(observation, "construction_conflict", False)
        ):
            unmeasurable.append({
                "object_name": getattr(observation, "object_name", ""),
                "map_id": getattr(observation, "map_id", ""),
                "reason": (
                    "design map has a construction conflict"
                    if getattr(observation, "construction_conflict", False)
                    else "design map is not verified"
                ),
                "truncated": bool(getattr(observation, "truncated", False)),
                "omitted_samples": int(
                    getattr(observation, "omitted_samples", 0) or 0
                ),
            })
            continue
        before_groups = getattr(observation, "sample_to_group_before", None) or {}
        removed = set(getattr(observation, "samples_removed", None) or [])
        for sample in sorted(removed):
            record({"kind": "sample_removed", "sample": sample},
                   sample in declared_samples or before_groups.get(sample) in declared_groups)
            referenced.add(str(sample))
        for sample in getattr(observation, "samples_added", None) or []:
            record({"kind": "sample_added", "sample": sample}, False)
            referenced.add(str(sample))
        for sample, group_id in (getattr(observation, "samples_moved", None) or {}).items():
            change = {"kind": "sample_moved", "sample": str(sample), "group_id": str(group_id)}
            record(change, _change_matches_regrouping(regroup, change))
            referenced.add(str(sample))
        for detail in getattr(observation, "group_changes", None) or []:
            change = {"kind": "group_changed", "detail": str(detail)}
            action, _, group = str(detail).partition(":")
            members = {sample for sample, prior in before_groups.items() if prior == group}
            declared_removal = (
                action == "removed" and group in declared_groups and bool(members)
                and members.issubset(removed)
            )
            record(change, declared_removal or _change_matches_regrouping(regroup, change))
    authorized = bool(changes) and not undeclared and mandate_authorization(
        mandate or getattr(state, "research_mandate", None), declaration,
        state=state,
    ) if declaration is not None else False
    consent_matches = False
    if accepted_design and changes and not authorized:
        consent_matches = _accepted_design_matches(
            accepted_design,
            observations if consent_observations is None else consent_observations,
            declaration=declaration,
            stage=stage,
            lineage_id=lineage_id,
            mandate_version=mandate_version,
        )
    trigger = bool(changes) and not consent_matches and not authorized
    return {
        "trigger": trigger,
        "code": "design_change_observed" if trigger else None,
        "changes": changes[:200],
        "undeclared_changes": undeclared[:200],
        "policy_changes": changes[:200] if trigger else [],
        "unmeasurable": unmeasurable[:50],
        "declaration": payload,
        "mandate_authorized": authorized,
        "accepted_design_matched": consent_matches,
        "declared_groups": sorted(declared_groups),
        "referenced_samples": sorted(referenced),
    }


def _accepted_design_matches(
    consent: Dict[str, Any],
    observations: Iterable[Any],
    *,
    declaration: Any,
    stage: str,
    lineage_id: str,
    mandate_version: Optional[int],
) -> bool:
    if not isinstance(consent, dict):
        return False
    if declaration is None or consent.get("declaration_id") != getattr(declaration, "id", None):
        return False
    if str(consent.get("stage") or "") != str(stage or ""):
        return False
    if str(consent.get("lineage_id") or "main") != str(lineage_id or "main"):
        return False
    if mandate_version is not None and int(
        consent.get("mandate_version") or 0
    ) != int(mandate_version):
        return False
    exact = consent.get("observations")
    if not isinstance(exact, list):
        return False
    observed = [_observed_design(item) for item in observations]
    # Older exact consents retained both sample sets and the post-change mapping.
    if "observation_version" not in consent:
        for item in observed:
            del item["sample_to_group_before"]
    return exact == observed


def _observed_design(item: Any) -> Dict[str, Any]:
    return {
        "map_id": str(getattr(item, "map_id", "") or ""),
        "object_name": str(getattr(item, "object_name", "") or ""),
        "measurable": bool(getattr(item, "measurable", False)),
        "complete": bool(getattr(item, "complete", False)),
        "samples_before": sorted(getattr(item, "samples_before", None) or []),
        "samples_after": sorted(getattr(item, "samples_after", None) or []),
        "sample_to_group_before": dict(getattr(item, "sample_to_group_before", None) or {}),
        "sample_to_group_after": dict(getattr(item, "sample_to_group_after", None) or {}),
    }


def exact_design_consent(
    observations: Iterable[Any],
    *,
    declaration: Any,
    dispatch_id: str,
    review_id: str,
    stage: str,
    lineage_id: str,
    mandate_version: Optional[int],
) -> Dict[str, Any]:
    """Host-bound exact observed-design consent stored on a user BatchReview."""
    return {
        "declaration_id": str(getattr(declaration, "id", "") or ""),
        "dispatch_id": str(dispatch_id or ""),
        "review_id": str(review_id or ""),
        "stage": str(stage or ""),
        "lineage_id": str(lineage_id or "main"),
        "mandate_version": mandate_version,
        "observation_version": 2,
        "observations": [_observed_design(item) for item in observations or []],
    }
