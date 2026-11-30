"""Host conclusion-readiness bookkeeping for final direction/integration results."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional, Set

from backend.models.schema_parts.review import ConclusionReadiness
from backend.services.claim_ledger import claim_visible_for_state


def _digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
        .encode()
    ).hexdigest()[:24]


def _claim_index(state: Any) -> Dict[str, Any]:
    return {
        str(claim.id): claim
        for claim in (getattr(state, "claims", None) or [])
        if claim_visible_for_state(claim, state)
    }


def _target_claims(
    state: Any,
    result: Any,
    *,
    scope: str,
) -> tuple[List[Any], List[str]]:
    claims = _claim_index(state)
    targets: List[Any] = []
    missing: List[str] = []
    seen: Set[str] = set()
    for raw_id in getattr(result, "claim_ids", None) or []:
        claim_id = str(raw_id or "")
        if not claim_id or claim_id in seen:
            continue
        seen.add(claim_id)
        claim = claims.get(claim_id)
        if (
            claim is None
            or str(getattr(claim, "scope", "") or "") != scope
            or str(getattr(claim, "lifecycle", "active") or "active") != "active"
        ):
            missing.append(f"missing or non-final {scope} claim {claim_id}")
            continue
        targets.append(claim)
    if not targets:
        missing.append(f"no_target_claims:{scope}")
    return targets, missing


def assess_conclusion_readiness(
    state: Any,
    result: Any,
    *,
    direction_sources: Optional[Iterable[Any]] = None,
) -> ConclusionReadiness:
    """Assess only actual final direction/integration results.

    Stage 1 annotation and same-round Stage 2 direction-discovery results do not
    acquire a new conclusion-readiness gate.  No claim status is changed here.
    """
    phase = str(getattr(result, "phase", "") or "")
    scope = "integration" if phase == "integration" else "direction"
    lineage = str(
        getattr(result, "lineage_id", None)
        or getattr(state, "restore_branch_id", None)
        or "main"
    )
    round_number = int(getattr(result, "round_number", 0) or 0)
    missing: List[str] = []
    targets: List[Any] = []
    source_claim_ids: Set[str] = set()
    source_results: List[dict] = []
    applicable = phase in {"innovation", "integration"}
    if applicable:
        targets, missing = _target_claims(state, result, scope=scope)

    if scope == "direction":
        for claim in targets:
            status = str(getattr(claim, "status", "") or "")
            reason = str(getattr(claim, "status_reason", "") or "").strip()
            if status == "candidate":
                missing.append(f"claim {claim.id} still has candidate status")
            if not reason:
                missing.append(f"claim {claim.id} has no status reason")

    claim_index = _claim_index(state)
    if scope == "integration":
        allowed_direction_claim_ids: Set[str] = {
            str(value) for value in source_claim_ids if str(value)
        }
        for source in direction_sources or []:
            raw = source if isinstance(source, dict) else source.model_dump(mode="json")
            values = raw.get("claim_ids") or []
            identity = {
                key: raw.get(key) for key in (
                    "round_number", "lineage_id", "result_identity_key", "direction_key",
                ) if key in raw
            }
            identity["claim_ids"] = list(values)
            source_results.append(identity)
            if raw.get("source_unavailable") or (
                "round_number" in raw and raw.get("round_number") is None
            ):
                missing.append(f"integration source result unavailable or changed: {identity}")
            allowed_direction_claim_ids.update(
                str(value) for value in values if str(value)
            )
        source_claim_ids = set(allowed_direction_claim_ids)
        for claim in targets:
            relation_targets = [
                str(getattr(rel, "to_claim", "") or "")
                for rel in (getattr(state, "claim_relations", None) or [])
                if str(getattr(rel, "from_claim", "") or "") == str(claim.id)
            ]
            valid = False
            for target_id in relation_targets:
                target = claim_index.get(target_id)
                usable = (
                    target is not None
                    and target_id != str(claim.id)
                    and target_id in allowed_direction_claim_ids
                    and str(getattr(target, "scope", "") or "") == "direction"
                    and str(getattr(target, "lifecycle", "active") or "active")
                    in {"active", "provisional"}
                )
                if usable:
                    valid = True
                else:
                    missing.append(
                        f"integration claim {claim.id} declares unavailable direction source {target_id}"
                    )
            if not valid:
                missing.append(
                    f"integration claim {claim.id} has no exact visible "
                    "direction-source relation"
                )

    target_ids = {str(claim.id) for claim in targets}
    relation_material = [
        [
            str(getattr(rel, "from_claim", "") or ""),
            str(getattr(rel, "to_claim", "") or ""),
            str(getattr(rel, "relation", "") or ""),
        ]
        for rel in (getattr(state, "claim_relations", None) or [])
        if (
            str(getattr(rel, "from_claim", "") or "") in target_ids
            or str(getattr(rel, "to_claim", "") or "") in target_ids
        )
        and str(getattr(rel, "from_claim", "") or "") in claim_index
        and str(getattr(rel, "to_claim", "") or "") in claim_index
    ]
    material = {
        "result": {
            "round_number": round_number,
            "phase": phase,
            "lineage_id": lineage,
            "claim_ids": list(getattr(result, "claim_ids", None) or []),
            "source_claim_ids": sorted(source_claim_ids),
        },
        "source_results": source_results,
        "source_claims": [
            claim_index[claim_id].model_dump(mode="json")
            for claim_id in sorted(source_claim_ids) if claim_id in claim_index
        ],
        "relations": relation_material,
        "targets": [
            {
                "id": str(claim.id),
                "status": str(getattr(claim, "status", "") or ""),
                "status_reason": str(getattr(claim, "status_reason", "") or ""),
                "lifecycle": str(getattr(claim, "lifecycle", "active") or ""),
            }
            for claim in targets
        ],
        "missing": missing,
    }
    return ConclusionReadiness(
        checked_round=round_number,
        lineage_id=lineage,
        stage=str(getattr(getattr(state, "current_plan", None), "stage", "") or ""),
        scope=scope,
        ready=applicable and not missing,
        missing=missing[:80],
        target_claim_ids=[str(claim.id) for claim in targets][:80],
        source_claim_ids=sorted(source_claim_ids),
        source_results=source_results,
        checked_at=datetime.now(timezone.utc),
        fingerprint=_digest(material),
    )


def assessment_unavailable_readiness(
    state: Any, result: Any, error: BaseException,
) -> ConclusionReadiness:
    """Fail-closed readiness snapshot when assessment itself raises."""
    phase = str(getattr(result, "phase", "") or "")
    scope = "integration" if phase == "integration" else "direction"
    lineage = str(
        getattr(result, "lineage_id", None)
        or getattr(state, "restore_branch_id", None)
        or "main"
    )
    reason = f"assessment_unavailable:{type(error).__name__}:{error}"
    return ConclusionReadiness(
        checked_round=int(getattr(result, "round_number", 0) or 0),
        lineage_id=lineage,
        stage=str(getattr(getattr(state, "current_plan", None), "stage", "") or ""),
        scope=scope,  # type: ignore[arg-type]
        ready=False,
        missing=[reason[:1500]],
        target_claim_ids=[
            str(value) for value in (getattr(result, "claim_ids", None) or [])
        ][:80],
        checked_at=datetime.now(timezone.utc),
        fingerprint=_digest({
            "assessment_unavailable": reason,
            "result": {
                "round_number": int(getattr(result, "round_number", 0) or 0),
                "phase": phase,
                "lineage_id": lineage,
                "claim_ids": list(getattr(result, "claim_ids", None) or []),
            },
        }),
    )


def readiness_applicable(result: Any) -> bool:
    return str(getattr(result, "phase", "") or "") in {"innovation", "integration"}


def record_user_limitation_acceptance(
    state: Any,
    *,
    trigger_code: str,
    trigger_detail: str,
    round_number: int,
    lineage_id: str,
    decision_id: str = "",
    actor: str = "user",
    policy_code: str = "",
) -> None:
    """Record user authority without changing readiness/claim status.

    ``actor`` stays ``"user"`` for every existing caller; a timer that
    finalized the disclosed limitation passes ``actor="timer"`` and its
    ``policy_code`` so the record never claims user authority.  An ordinary
    mode timer (no B5b policy) uses ``policy_code="ordinary_timer"`` and the
    same lineage-aware durable record.
    """
    if trigger_code not in {
        "conclusion_not_ready", "core_claim_contradiction", "sample_count_conflict",
        "annotation_low_confidence", "annotation_validation_failed",
        "annotation_partition_unverified", "conclusion_readiness_assessment_failed",
    }:
        return
    sandbox = dict(getattr(state, "sandbox_state", None) or {})
    rows = list(sandbox.get("conclusion_limitations") or [])
    entry = {
        "trigger": trigger_code,
        "detail": str(trigger_detail or "")[:1800],
        "round_number": int(round_number or 0),
        "lineage_id": str(lineage_id or "main"),
        "decision_id": str(decision_id or ""),
        "accepted_by": str(actor or "user"),
    }
    if policy_code:
        entry["policy_code"] = str(policy_code)
    if entry not in rows:
        rows.append(entry)
    sandbox["conclusion_limitations"] = rows[-40:]
    state.sandbox_state = sandbox


def current_round_readiness(state: Any) -> Optional[tuple[Any, ConclusionReadiness]]:
    """Evaluate the exact committed current-round result, if applicable."""
    from backend.services.lineage_visibility import current_lineage_id

    lineage = current_lineage_id(state)
    result = next(
        (
            item for item in reversed(getattr(state, "round_results", None) or [])
            if int(getattr(item, "round_number", 0) or 0)
            == int(getattr(state, "current_round", 0) or 0)
            and str(getattr(item, "lineage_id", "main") or "main") == lineage
        ),
        None,
    )
    if result is None or not readiness_applicable(result):
        return None
    saved = getattr(result, "conclusion_readiness", None)
    if (
        str(getattr(result, "phase", "") or "") == "integration"
        and saved is not None
    ):
        # Reassess the exact synthesis input claim identities retained in the
        # committed result. A relation/status/source edit after synthesis must
        # not keep serving the stale ready snapshot, while the historical
        # result snapshot itself remains unchanged.
        sources = []
        for identity in saved.source_results or []:
            source = dict(identity)
            actual = next((item for item in (state.round_results or []) if all(
                getattr(item, key, None) == identity.get(key)
                for key in ("round_number", "lineage_id", "result_identity_key", "direction_key")
                if key in identity
            )), None)
            source["source_unavailable"] = (
                actual is None
                or not any(key in identity for key in ("round_number", "result_identity_key"))
                or set(actual.claim_ids or []) != set(identity.get("claim_ids") or [])
            )
            sources.append(source)
        if not sources:
            sources = [{
                "claim_ids": list(saved.source_claim_ids or []),
                "source_unavailable": True,
            }]
        recomputed = assess_conclusion_readiness(
            state, result, direction_sources=sources,
        )
        if (
            str(saved.fingerprint or "")
            and str(saved.fingerprint) == str(recomputed.fingerprint)
        ):
            return result, saved
        return result, recomputed
    # Gate-time reassessment is read-only: the committed result keeps the
    # readiness snapshot produced inside its synthesis commit.
    return result, assess_conclusion_readiness(state, result)
