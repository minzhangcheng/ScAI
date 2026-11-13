"""Cohort-declaration validation, mandate authorization and design triggers."""
from __future__ import annotations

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


def known_samples(state: Any) -> set[str]:
    samples: set[str] = set()
    for design_map in getattr(state, "design_maps", None) or []:
        samples.update(str(value) for value in (design_map.sample_to_group or {}))
    for record in getattr(state, "detected_sample_counts", None) or []:
        evidence = str(getattr(record, "evidence", "") or "")
        if not evidence:
            continue
    return {value for value in samples if value}


def normalize_sample_refs(state: Any, values: Iterable[Any]) -> Tuple[List[str], List[str]]:
    normalized: List[str] = []
    unknown: List[str] = []
    universe = known_samples(state)
    for value in values or []:
        text = _text(value)
        if not text:
            continue
        if universe and text not in universe:
            unknown.append(text)
            continue
        if text not in normalized:
            normalized.append(text)
    return normalized, unknown


def validate_declaration(
    state: Any,
    plan: Any,
    raw: Any,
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

    excluded_samples, unknown_samples = normalize_sample_refs(
        state, draft.excluded_samples,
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
    for observation in observations or []:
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
        for sample in getattr(observation, "samples_removed", None) or []:
            changes.append({"kind": "sample_removed", "sample": sample})
            referenced.add(str(sample))
        for sample in getattr(observation, "samples_added", None) or []:
            changes.append({"kind": "sample_added", "sample": sample})
            referenced.add(str(sample))
        for sample, group_id in (getattr(observation, "samples_moved", None) or {}).items():
            changes.append({
                "kind": "sample_moved", "sample": str(sample),
                "group_id": str(group_id),
            })
            referenced.add(str(sample))
        for change in getattr(observation, "group_changes", None) or []:
            changes.append({"kind": "group_changed", "detail": str(change)})
    declared_samples = set(payload["excluded_samples"])
    declared_groups = set(payload["excluded_groups"])
    regroup = normalize_regrouping(payload["regrouping"])
    undeclared = []
    for change in changes:
        if change["kind"] == "sample_removed":
            if change["sample"] not in declared_samples:
                undeclared.append(change)
        elif change["kind"] == "sample_added":
            # A subset exclusion never authorizes adding a new sample.
            undeclared.append(change)
        else:
            if not _change_matches_regrouping(regroup, change):
                undeclared.append(change)
    authorized = bool(changes) and not undeclared and mandate_authorization(
        mandate or getattr(state, "research_mandate", None), declaration,
        state=state,
    ) if declaration is not None else False
    consent_matches = False
    if accepted_design and undeclared:
        consent_matches = _accepted_design_matches(
            accepted_design,
            observations,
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
    stage: str,
    lineage_id: str,
    mandate_version: Optional[int],
) -> bool:
    if not isinstance(consent, dict):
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
    observed = []
    for item in observations or []:
        observed.append({
            "map_id": str(getattr(item, "map_id", "") or ""),
            "object_name": str(getattr(item, "object_name", "") or ""),
            "measurable": bool(getattr(item, "measurable", False)),
            "complete": bool(getattr(item, "complete", False)),
            "samples_before": sorted(getattr(item, "samples_before", None) or []),
            "samples_after": sorted(getattr(item, "samples_after", None) or []),
            "sample_to_group_after": dict(
                getattr(item, "sample_to_group_after", None) or {}
            ),
        })
    return exact == observed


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
        "observations": [
            {
                "map_id": str(getattr(item, "map_id", "") or ""),
                "object_name": str(getattr(item, "object_name", "") or ""),
                "measurable": bool(getattr(item, "measurable", False)),
                "complete": bool(getattr(item, "complete", False)),
                "samples_before": sorted(getattr(item, "samples_before", None) or []),
                "samples_after": sorted(getattr(item, "samples_after", None) or []),
                "sample_to_group_after": dict(
                    getattr(item, "sample_to_group_after", None) or {}
                ),
            }
            for item in observations or []
        ],
    }
