"""Durable independent Supervisor review of bounded co-PI decisions."""
from __future__ import annotations

import asyncio
import hashlib
import json
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional

from backend.models.schema_parts.review import IndependentReviewRecord


class ReviewerBusy(RuntimeError):
    """A live reviewer attempt is already owned by another invocation."""


def _digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
        .encode()
    ).hexdigest()[:24]


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def policy_digest(mandate: Any, *, reviewer_enabled: bool = True) -> str:
    return _digest({
        "mandate": (
            mandate.model_dump(mode="json") if mandate is not None else None
        ),
        "reviewer_enabled": bool(reviewer_enabled),
    })


def ledger_summary(
    state: Any, *, limit: int = 40, required_claim_ids: Iterable[str] = (),
) -> List[Dict[str, Any]]:
    """Visible claim/evidence projection with technical, non-scientific labels."""
    from backend.services.claim_ledger import claim_visible_for_state

    links_by_claim: Dict[str, List[Any]] = {}
    for link in getattr(state, "evidence_links", None) or []:
        links_by_claim.setdefault(str(getattr(link, "claim_id", "")), []).append(link)
    required = {str(value) for value in required_claim_ids if value}
    summary: List[Dict[str, Any]] = []
    claims = sorted(
        getattr(state, "claims", None) or [],
        key=lambda claim: str(claim.id) not in required,
    )
    for claim in claims:
        if len(summary) >= limit and str(claim.id) not in required:
            continue
        if not claim_visible_for_state(claim, state):
            continue
        if str(getattr(claim, "lifecycle", "active") or "active") not in {
            "active", "provisional",
        }:
            continue
        summary.append({
            "id": str(claim.id),
            "text": str(claim.text)[:1200],
            "scope": str(getattr(claim, "scope", "") or ""),
            "status": str(getattr(claim, "status", "") or ""),
            "status_reason": str(getattr(claim, "status_reason", "") or "")[:800],
            "core": bool(getattr(claim, "core", False)),
            "lifecycle": str(getattr(claim, "lifecycle", "active") or "active"),
            "lineage_id": str(getattr(claim, "lineage_id", "main") or "main"),
            "evidence": [
                {
                    "id": str(getattr(link, "id", "") or ""),
                    "stance": str(getattr(link, "stance", "") or ""),
                    "kind": str(getattr(link, "kind", "") or ""),
                    "source_valid": getattr(link, "source_valid", None),
                    "validation_note": str(
                        getattr(link, "validation_note", "") or ""
                    )[:500],
                }
                for link in (
                    links_by_claim.get(str(claim.id), [])
                    if str(claim.id) in required
                    else links_by_claim.get(str(claim.id), [])[:8]
                )
            ],
        })
    return summary


def report_material(state: Any, lineage_id: str) -> Dict[str, Any]:
    """Stable structured disclosures used by report fingerprints/rendering."""
    from backend.services.lineage_visibility import (
        current_lineage_id, record_visible_for_state,
    )
    from backend.services.run_budget import report_projection

    target = str(lineage_id or "main")
    current = current_lineage_id(state)

    def _visible(record: Any) -> bool:
        lineage = str(
            getattr(record, "lineage_id", None)
            or getattr(record, "origin_lineage_id", None)
            or "main"
        )
        if lineage == target:
            return True
        return target == current and record_visible_for_state(record, state)

    reviews = [
        {
            "id": record.id,
            "attempt_id": record.attempt_id,
            "kind": record.kind,
            "status": record.status,
            "outcome": record.outcome,
            "reasoning": record.reasoning,
            "issues": list(record.issues or []),
            "gate": record.gate,
            "gate_instance_id": record.gate_instance_id,
            "review_id": record.review_id,
            "dispatch_id": record.dispatch_id,
            "proposal_revision": int(record.proposal_revision or 0),
            "round_number": int(record.round_number or 0),
            "stage": record.stage,
            "lineage_id": record.lineage_id,
            "inherited": str(record.lineage_id or "main") != target,
            "reviewer_enabled_snapshot": bool(
                record.reviewer_enabled_snapshot
            ),
            "reviewer_available": bool(record.reviewer_available),
            "reviewer_model": record.reviewer_model,
            "technical_retries": list(record.technical_retries),
            "completion_truncated": record.completion_truncated,
            "applied": bool(record.applied),
            "application_key": record.application_key,
            "stale_reason": record.stale_reason,
        }
        for record in (getattr(state, "independent_reviews", None) or [])
        if _visible(record)
    ]
    triggers = [
        {
            "id": record.id,
            "claim_id": record.claim_id,
            "evidence_link_ids": list(record.evidence_link_ids or []),
            "stored_source_valid": list(record.stored_source_valid or []),
            "resolved_source_validity": list(
                record.resolved_source_validity or []
            ),
            "validation_notes": list(record.validation_notes or []),
            "round_number": int(record.round_number or 0),
            "lineage_id": record.lineage_id,
            "inherited": str(record.lineage_id or "main") != target,
            "direction_key": record.direction_key,
            "fingerprint": record.fingerprint,
            "escalation_id": record.escalation_id,
        }
        for record in (getattr(state, "ledger_triggers", None) or [])
        if _visible(record)
    ]
    readiness = []
    for result in getattr(state, "round_results", None) or []:
        if str(getattr(result, "lineage_id", None) or "main") != target:
            continue
        item = getattr(result, "conclusion_readiness", None)
        if item is None:
            continue
        readiness.append({
            "round_number": int(getattr(result, "round_number", 0) or 0),
            "scope": item.scope,
            "ready": bool(item.ready),
            "missing": list(item.missing or []),
            "target_claim_ids": list(item.target_claim_ids or []),
            "source_claim_ids": list(
                getattr(item, "source_claim_ids", None) or []
            ),
            "source_results": list(getattr(item, "source_results", None) or []),
            "fingerprint": item.fingerprint,
            "stage": item.stage,
            "lineage_id": item.lineage_id,
        })
    parks = [
        {
            "id": park.id,
            "park_key": park.park_key,
            "dispatch_id": park.dispatch_id,
            "round_number": int(park.round_number or 0),
            "stage": park.stage,
            "lineage_id": park.lineage_id,
            "inherited": str(park.lineage_id or "main") != target,
            "status": park.status,
            "resolution_phase": park.resolution_phase,
            "question_digest": park.question_digest,
            "checkpoint_name": park.checkpoint_name,
            "answer_checkpoint_name": park.answer_checkpoint_name,
            "checkpoint_answer_digest": park.checkpoint_answer_digest,
            "answer_digest": park.answer_digest,
            "answered_by": park.answered_by,
            "policy_code": park.policy_code,
            "escalation_id": park.escalation_id,
            "remaining_limitations": list(
                (park.result_summary or {}).get("remaining_limitations") or []
            ),
        }
        for park in (
            getattr(getattr(state, "round_loop", None), "mid_batch_parks", None)
            or []
        )
        if _visible(park)
    ]
    mandate = getattr(state, "research_mandate", None)
    return {
        "independent_reviewer_enabled": bool(
            getattr(state, "independent_reviewer_enabled", False)
        ),
        "independent_reviews": sorted(reviews, key=lambda item: item["id"]),
        "reviewer_output_limit": {
            "max_tokens": 1200,
            "known_completions": sum(item["completion_truncated"] is not None for item in reviews),
            "truncated": sum(item["completion_truncated"] is True for item in reviews),
        },
        "ledger_triggers": sorted(triggers, key=lambda item: item["id"]),
        "conclusion_readiness": sorted(
            readiness, key=lambda item: item["round_number"],
        ),
        "run_budget": report_projection(
            state, mandate, lineage_id=target,
        ),
        "mid_batch_parks": sorted(parks, key=lambda item: item["id"]),
        "conclusion_limitations": [
            {
                **dict(item),
                "inherited": str(
                    (item or {}).get("lineage_id") or "main"
                ) != target,
            }
            for item in (
                (getattr(state, "sandbox_state", None) or {}).get(
                    "conclusion_limitations", []
                ) or []
            )
            if isinstance(item, dict)
            and (
                str(item.get("lineage_id") or "main") == target
                or (
                    target == current
                    and record_visible_for_state(item, state)
                )
            )
        ],
    }


def consultation_summary(state: Any, *, limit: int = 20) -> List[Dict[str, Any]]:
    from backend.services.literature_ledger import consultation_rows

    rows = consultation_rows(state)
    return [
        {
            "id": str(getattr(row, "id", "") or ""),
            "status": str(getattr(row, "status", "") or ""),
            "query": str(getattr(row, "query", "") or "")[:500],
            "review_attempt_id": str(
                getattr(row, "review_attempt_id", "") or ""
            ),
        }
        for row in rows[-limit:]
    ]


def owner_cursor_digest(value: Any) -> str:
    return _digest(value or {})


def reviewer_available(workflow: Any, state: Any) -> bool:
    if not bool(getattr(state, "independent_reviewer_enabled", False)):
        return False
    from backend.models.schemas import TaskStatus

    if getattr(state, "status", None) in {
        TaskStatus.PAUSED, TaskStatus.STOPPED, TaskStatus.GENERATING_REPORT,
        TaskStatus.COMPLETED, TaskStatus.FAILED,
    }:
        return False
    if bool(getattr(getattr(state, "round_loop", None), "user_summary_requested", False)):
        return False
    ensure = getattr(workflow, "ensure_agent_ready", None)
    if callable(ensure):
        try:
            ensure("supervisor")
        except Exception:
            return False
    agent = getattr(workflow, "supervisor_agent", None)
    if agent is None:
        return False
    try:
        model = str(getattr(agent, "model", "") or "").strip()
    except Exception:
        return False
    return bool(model)


def _safe_batch_projection(batch: Any) -> Dict[str, Any]:
    if not isinstance(batch, dict):
        return {}
    allowed = (
        "batch_id", "dispatch_id", "round_number", "budget_scope", "stage",
        "plan_id", "plan_version", "status", "summary", "error",
        "findings", "finding_records", "figures", "tables",
        "execution_receipts", "agent_suggestions", "work_done",
        "direction", "design_change", "design_observations", "readiness",
    )
    return {key: batch.get(key) for key in allowed if key in batch}


def build_review_payload(
    *,
    kind: str,
    proposal: Any,
    rationale: str = "",
    batch: Any = None,
    gate_context: Any = None,
    mandate: Any = None,
    source_record_ids: Optional[Iterable[str]] = None,
    ledger_summary: Any = None,
    consultations: Any = None,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    payload = {
        "kind": str(kind),
        "proposal": proposal,
        "rationale": str(rationale or ""),
        "current_batch": _safe_batch_projection(batch),
        "gate_context": {
            key: value for key, value in dict(gate_context or {}).items()
            if key in {
                "gate", "instance_id", "round_number", "stage", "mode",
                "mandate_version", "question_revision",
            }
        },
        "mandate": mandate.model_dump(mode="json") if mandate is not None else {},
        "source_record_ids": [str(item) for item in (source_record_ids or []) if str(item)],
        "ledger_summary": ledger_summary or [],
        "consultations": consultations or [],
    }
    if extra:
        # Explicit caller-provided reviewer material only; no co-PI history or
        # supervisor log can enter through this path.
        for key in (
            "annotation_source", "annotation_clusters", "direction_candidates",
            "selected_directions", "rejected_directions", "proposed_claims",
            "claim_relations",
        ):
            if key in extra:
                payload[key] = extra[key]
    return payload


def review_key(
    *,
    kind: str,
    gate: Optional[str],
    gate_instance_id: Optional[str],
    review_id: Optional[str],
    dispatch_id: Optional[str],
    proposal_revision: int,
    round_number: int,
    lineage_id: str,
    proposal_digest: str,
    evidence_fingerprint: str,
    policy_digest_value: str,
    owner_digest: str,
) -> str:
    return "review-" + _digest({
        "kind": kind, "gate": gate, "gate_instance_id": gate_instance_id,
        "review_id": review_id, "dispatch_id": dispatch_id,
        "proposal_revision": int(proposal_revision or 0),
        "round_number": int(round_number or 0),
        "lineage_id": str(lineage_id or "main"),
        "proposal_digest": proposal_digest,
        "evidence_fingerprint": evidence_fingerprint,
        "policy_digest": policy_digest_value,
        "owner_cursor_digest": owner_digest,
    })


def review_boundary_key(
    *,
    kind: str,
    gate: Optional[str],
    gate_instance_id: Optional[str],
    review_id: Optional[str],
    dispatch_id: Optional[str],
    proposal_revision: int,
    round_number: int,
    lineage_id: str,
    proposal_digest: str,
    evidence_fingerprint: str,
    owner_digest: str,
) -> str:
    """Material identity of a boundary independent of the reviewer setting."""
    return "review-boundary-" + _digest({
        "kind": kind, "gate": gate, "gate_instance_id": gate_instance_id,
        "review_id": review_id, "dispatch_id": dispatch_id,
        "proposal_revision": int(proposal_revision or 0),
        "round_number": int(round_number or 0),
        "lineage_id": str(lineage_id or "main"),
        "proposal_digest": proposal_digest,
        "evidence_fingerprint": evidence_fingerprint,
        "owner_cursor_digest": owner_digest,
    })


def find_review(state: Any, key: str) -> Optional[IndependentReviewRecord]:
    for record in getattr(state, "independent_reviews", None) or []:
        if str(getattr(record, "review_key", "") or "") == str(key):
            return record
    return None


def _record_boundary_key(record: IndependentReviewRecord) -> str:
    return review_boundary_key(
        kind=record.kind,
        gate=record.gate,
        gate_instance_id=record.gate_instance_id,
        review_id=record.review_id,
        dispatch_id=record.dispatch_id,
        proposal_revision=record.proposal_revision,
        round_number=record.round_number,
        lineage_id=record.lineage_id,
        proposal_digest=record.proposal_digest,
        evidence_fingerprint=record.evidence_fingerprint,
        owner_digest=record.owner_cursor_digest,
    )


def find_boundary_review(
    state: Any, boundary_key: str,
) -> Optional[IndependentReviewRecord]:
    for record in reversed(getattr(state, "independent_reviews", None) or []):
        if _record_boundary_key(record) == boundary_key:
            return record
    return None


def find_review_by_attempt(
    state: Any, attempt_id: str,
) -> Optional[IndependentReviewRecord]:
    for record in getattr(state, "independent_reviews", None) or []:
        if str(getattr(record, "attempt_id", "") or "") == str(attempt_id):
            return record
    return None


async def _require_current_owner(workflow: Any, state: Any) -> Any:
    """Return the authoritative cached state or fail closed if replaced."""
    from backend.state import get_session_lock, sessions
    from backend.services.session_store import ensure_session_loaded

    session_id = str(getattr(state, "id", "") or "")
    if not session_id:
        return state
    async with get_session_lock(session_id):
        current = sessions.get(session_id)
        if current is None:
            current = await ensure_session_loaded(session_id)
        if current is None:
            return state
        if current is not state:
            raise ReviewerBusy(
                "The independent review owner changed; the old proposal is "
                "not reviewed or applied."
            )
        return current


async def _persist(workflow: Any, state: Any) -> Any:
    """Save only the authoritative current cached session under its lock."""
    from backend.state import get_session_lock, sessions
    from backend.services.session_store import (
        async_save_session, ensure_session_loaded, update_session_cache,
    )

    session_id = str(getattr(state, "id", "") or "")
    if not session_id:
        from backend.workflow.agent_nodes.text_plan_batch import (
            persist_review_state,
        )

        if not await persist_review_state(workflow, state):
            raise RuntimeError("The independent review audit could not be saved")
        return state
    async with get_session_lock(session_id):
        current = sessions.get(session_id)
        if current is None:
            current = await ensure_session_loaded(session_id)
        if current is None:
            if _has_durable_owner(workflow, state):
                # A formerly durable session whose store target vanished must
                # never be resurrected from this stale graph copy.
                raise ReviewerBusy(
                    "The durable session owner disappeared; the stale review "
                    "state was not saved."
                )
            # This owner has no state callback. Keep the normal forced disk
            # write under the session lock without entering a callback that
            # could acquire the same lock.
            current = state
        if current is not state:
            raise ReviewerBusy(
                "The independent review audit owner changed; the stale state "
                "was not saved."
            )
        saved = await async_save_session(session_id, current, force=True)
        if saved is not True:
            raise RuntimeError("The independent review audit could not be saved")
        return current


def _has_durable_owner(workflow: Any, state: Any) -> bool:
    if callable(getattr(workflow, "state_callback", None)):
        return True
    try:
        from backend.state import sessions

        return sessions.get(str(getattr(state, "id", "") or "")) is not None
    except Exception:
        return False


def _inflight(workflow: Any) -> set[str]:
    values = getattr(workflow, "_phase4_review_inflight", None)
    if values is None:
        values = set()
        workflow._phase4_review_inflight = values
    return values


def settled_review_stale_reason(
    state: Any, record: IndependentReviewRecord,
) -> str:
    """Current-owner/terminal checks before reusing or applying a settled row."""
    from backend.models.schemas import TaskStatus
    from backend.services.gate_decisions import gate_context

    # Pause only blocks application; it must not poison a settled agreement.
    # validate_review_for_application rejects at apply time while paused, and
    # the same exact record remains reusable after resume.
    if getattr(state, "status", None) in {
        TaskStatus.STOPPED, TaskStatus.COMPLETED,
        TaskStatus.FAILED, TaskStatus.GENERATING_REPORT,
    }:
        return "The session reached a terminal/report state before application."
    if bool(getattr(getattr(state, "round_loop", None), "user_summary_requested", False)):
        return "The user stopped the session before the review result was applied."
    if record.gate is not None:
        context = gate_context(state, record.gate)
        if not isinstance(context, dict) or not context:
            return "The captured gate context is no longer current."
        if (
            record.gate_instance_id
            and str(context.get("instance_id") or "")
            != str(record.gate_instance_id)
        ):
            return "The captured gate instance was replaced."
        if context.get("terminal_recorded") or context.get("presentation_resolved"):
            return "The gate was already resolved by a user or timer action."
        return ""
    pending = getattr(getattr(state, "round_loop", None), "pending_execution_review", None)
    if record.kind in {"stage1_close", "core_claim"}:
        if pending is None:
            return "The reviewed batch proposal is no longer current."
        if (
            str(getattr(pending, "review_id", "") or "")
            != str(record.review_id or "")
            or str(getattr(pending, "dispatch_id", "") or "")
            != str(record.dispatch_id or "")
            or int(getattr(pending, "proposal_revision", 0) or 0)
            != int(record.proposal_revision or 0)
        ):
            return "The reviewed batch proposal was replaced."
        if str(getattr(pending, "validation_actor", "co_pi") or "") != "co_pi":
            return "A user/timer answer superseded the reviewed proposal."
        if bool(getattr(pending, "decision_finalized", False)):
            return "The reviewed batch was already finalized."
    return ""


async def _current_state_for_settlement(workflow: Any, state: Any) -> Any:
    """Fetch current cached state without requiring it to be the old object."""
    from backend.state import get_session_lock, sessions
    from backend.services.session_store import ensure_session_loaded

    session_id = str(getattr(state, "id", "") or "")
    if not session_id:
        return state
    async with get_session_lock(session_id):
        current = sessions.get(session_id)
        if current is None:
            current = await ensure_session_loaded(session_id)
        return current or state


def _settle(
    record: IndependentReviewRecord,
    outcome: str,
    *,
    reasoning: str = "",
    issues: Optional[List[str]] = None,
    model: str = "",
) -> None:
    record.status = "settled"
    record.outcome = outcome  # type: ignore[assignment]
    record.reasoning = str(reasoning or "")[:6000]
    record.issues = list(issues or [])[:30]
    record.reviewer_model = str(model or "")[:200]
    record.settled_at = utcnow()


async def review_decision(
    workflow: Any,
    state: Any,
    *,
    kind: str,
    proposal: Any,
    rationale: str = "",
    gate: Optional[str] = None,
    gate_instance_id: Optional[str] = None,
    review_id: Optional[str] = None,
    dispatch_id: Optional[str] = None,
    proposal_revision: int = 0,
    round_number: int = 0,
    stage: str = "",
    lineage_id: str = "",
    mandate: Any = None,
    source_record_ids: Optional[Iterable[str]] = None,
    ledger_summary: Any = None,
    consultations: Any = None,
    batch: Any = None,
    gate_context: Any = None,
    extra: Optional[Dict[str, Any]] = None,
    owner_cursor: Any = None,
) -> Optional[IndependentReviewRecord]:
    """Allocate/reuse one durable review attempt and settle its audit result."""
    if (
        not bool(getattr(state, "independent_reviewer_enabled", False))
        and not _has_durable_owner(workflow, state)
    ):
        # Headless/legacy owners preserve the disabled no-op without a session
        # store lookup. A real durable owner still captures the disabled
        # prospective-policy boundary below.
        return None
    current = await _require_current_owner(workflow, state)
    captured_enabled = bool(
        getattr(current, "independent_reviewer_enabled", False)
    )
    payload = build_review_payload(
        kind=kind, proposal=proposal, rationale=rationale, batch=batch,
        gate_context=gate_context, mandate=mandate,
        source_record_ids=source_record_ids, ledger_summary=ledger_summary,
        consultations=consultations, extra=extra,
    )
    proposal_digest = _digest(proposal)
    evidence_digest = _digest(payload)
    owner = owner_cursor_digest(owner_cursor)
    target_lineage = str(
        lineage_id
        or getattr(current, "restore_branch_id", None)
        or "main"
    )
    boundary = review_boundary_key(
        kind=kind, gate=gate, gate_instance_id=gate_instance_id,
        review_id=review_id, dispatch_id=dispatch_id,
        proposal_revision=proposal_revision, round_number=round_number,
        lineage_id=target_lineage, proposal_digest=proposal_digest,
        evidence_fingerprint=evidence_digest, owner_digest=owner,
    )
    inflight = _inflight(workflow)
    policy = policy_digest(
        mandate, reviewer_enabled=captured_enabled,
    )
    key = review_key(
        kind=kind, gate=gate, gate_instance_id=gate_instance_id,
        review_id=review_id, dispatch_id=dispatch_id,
        proposal_revision=proposal_revision, round_number=round_number,
        lineage_id=target_lineage,
        proposal_digest=proposal_digest,
        evidence_fingerprint=evidence_digest,
        policy_digest_value=policy, owner_digest=owner,
    )
    existing = (
        find_review(current, key)
        or find_boundary_review(current, boundary)
    )
    if existing is not None:
        if not existing.reviewer_enabled_snapshot:
            # A boundary captured while review was disabled remains under its
            # captured prospective policy and is never retroactively reviewed.
            return None
        if existing.status == "settled":
            reason = settled_review_stale_reason(current, existing)
            if reason:
                existing.stale_reason = reason
                await _persist(workflow, current)
            return existing
        if existing.status == "pending":
            if boundary in inflight:
                raise ReviewerBusy("Independent review attempt is already running")
            existing.status = "uncertain"
            existing.stale_reason = (
                "A retained pending review attempt was recovered without a live "
                "owner; no reviewer provider call was replayed."
            )
            existing.settled_at = utcnow()
            await _persist(workflow, current)
            return existing
        return existing

    record = IndependentReviewRecord(
        id="ireview_" + _digest(key)[:24],
        attempt_id="review-attempt-" + _digest(key)[:24],
        review_key=key,
        kind=kind,  # type: ignore[arg-type]
        gate=gate,  # type: ignore[arg-type]
        gate_instance_id=gate_instance_id,
        review_id=review_id,
        dispatch_id=dispatch_id,
        proposal_revision=int(proposal_revision or 0),
        round_number=int(round_number or 0),
        stage=str(stage or ""),
        lineage_id=target_lineage,
        mandate_version=int(getattr(mandate, "version", 1) or 1),
        policy_digest=policy,
        reviewer_enabled_snapshot=captured_enabled,
        proposal_digest=proposal_digest,
        evidence_fingerprint=evidence_digest,
        owner_cursor_digest=owner,
        source_record_ids=[str(item) for item in (source_record_ids or []) if str(item)],
        reviewer_available=(
            reviewer_available(workflow, current) if captured_enabled else False
        ),
        started_at=utcnow(),
    )
    if not captured_enabled and not _has_durable_owner(workflow, current):
        # Headless legacy owners without a persistence boundary keep the
        # existing disabled behavior; a real workflow always captures the
        # prospective policy record.
        return None
    if getattr(current, "independent_reviews", None) is None:
        current.independent_reviews = []
    if boundary in inflight:
        raise ReviewerBusy("Independent review attempt is already running")
    inflight.add(boundary)
    try:
        from backend.services.state_transaction import StateTransaction

        allocation = StateTransaction(current)
        current.independent_reviews.append(record)
        if not captured_enabled:
            record.status = "cancelled"
            record.stale_reason = (
                "Independent review was disabled when this proposal entered "
                "the boundary; the captured policy remains authoritative."
            )
            record.settled_at = utcnow()
            try:
                await _persist(workflow, current)
            except BaseException:
                allocation.rollback()
                raise
            return None
        try:
            await _persist(workflow, current)
        except BaseException:
            current.independent_reviews = [
                item for item in current.independent_reviews if item is not record
            ]
            raise
        if not record.reviewer_available:
            _settle(
                record, "unavailable",
                reasoning="No configured Supervisor reviewer is available for this decision.",
            )
            await _persist(workflow, current)
            return record

        import httpx
        from backend.workflow.helpers import WorkflowSupersededError, WorkflowTerminatedError

        result = None
        failure_reason = ""
        while True:
            try:
                result = await workflow.supervisor_agent.review_independent_decision(payload)
            except (WorkflowTerminatedError, WorkflowSupersededError):
                raise
            except Exception as exc:
                failure_reason = f"Reviewer call failed technically: {type(exc).__name__}"
                # Connection establishment failed before the model could receive
                # the request. Other transport failures may have produced a decision.
                if not isinstance(exc, (httpx.ConnectError, httpx.ConnectTimeout, ConnectionRefusedError)):
                    break
                if len(record.technical_retries) >= 2:
                    break
                owner_state = await _require_current_owner(workflow, current)
                if owner_state is not current or find_review_by_attempt(current, record.attempt_id) is not record:
                    raise ReviewerBusy("Review owner changed before retry") from exc
                if (record.status != "pending" or current.status.value == "paused"
                        or settled_review_stale_reason(current, record)):
                    break
                audit = StateTransaction(current)
                record.technical_retries.append(type(exc).__name__)
                try:
                    await _persist(workflow, current)
                except BaseException as error:
                    audit.rollback(error)
                    raise
            else:
                failure_reason = ""
                break

        authoritative = await _current_state_for_settlement(workflow, current)
        owner_replaced = authoritative is not current
        current_record = find_review_by_attempt(
            authoritative, record.attempt_id,
        )
        if current_record is None:
            # Never recreate a missing attempt or save the old graph state.
            detached = record.model_copy(deep=True)
            detached.status = "cancelled"
            detached.stale_reason = (
                "The exact review attempt was absent from the current session "
                "after the provider call; the result was not applied."
            )
            detached.settled_at = utcnow()
            if owner_replaced:
                raise ReviewerBusy(
                    "The review owner was replaced after the provider call; "
                    "the stale invocation cannot apply or save its result."
                )
            return detached
        if current_record.status != "pending":
            # Another owner already settled/cancelled this exact attempt while
            # the provider call was running; never overwrite that disposition.
            if owner_replaced:
                raise ReviewerBusy(
                    "The review owner was replaced after the provider call; "
                    "the stale invocation cannot apply or save its result."
                )
            return current_record
        from backend.services.state_transaction import StateTransaction

        transaction = StateTransaction(authoritative)
        stale_reason = ""
        if failure_reason:
            _settle(
                current_record, "failed", reasoning=failure_reason,
            )
        else:
            truncated = (result or {}).get("completion_truncated")
            if type(truncated) is bool:
                current_record.completion_truncated = truncated
            outcome = str((result or {}).get("outcome") or "malformed")
            if truncated is True or outcome not in {"agree", "disagree", "malformed"}:
                outcome = "malformed"
            _settle(
                current_record, outcome,
                reasoning=str((result or {}).get("reasoning") or ""),
                issues=list((result or {}).get("issues") or []),
                model=str(getattr(workflow.supervisor_agent, "model", "") or ""),
            )
        stale_reason = settled_review_stale_reason(
            authoritative, current_record,
        )
        if stale_reason:
            if getattr(authoritative, "status", None) is not None:
                from backend.models.schemas import TaskStatus

                if (
                    getattr(authoritative, "status", None)
                    in {TaskStatus.STOPPED, TaskStatus.COMPLETED, TaskStatus.FAILED}
                    or bool(
                        getattr(
                            getattr(authoritative, "round_loop", None),
                            "user_summary_requested", False,
                        )
                    )
                ):
                    current_record.status = "cancelled"
            current_record.stale_reason = stale_reason
        try:
            await _persist(workflow, authoritative)
        except BaseException:
            transaction.rollback()
            raise
        if owner_replaced:
            raise ReviewerBusy(
                "The review owner was replaced after the provider call; the "
                "stale invocation cannot apply or save its result."
            )
        return current_record
    finally:
        inflight.discard(boundary)


async def validate_review_for_application(
    workflow: Any,
    state: Any,
    record: Optional[IndependentReviewRecord],
    *,
    owner_cursor: Any = None,
    gate: Optional[str] = None,
    gate_instance_id: Optional[str] = None,
) -> Any:
    """Revalidate the exact owner/material immediately before applying.

    There must be no await between this check and the synchronous action
    mutation. Owner replacement, Stop/Pause, a user/timer answer, a replaced
    gate/proposal, or changed captured material fails closed.
    """
    if record is None:
        return state
    current = await _require_current_owner(workflow, state)
    if current is not state:
        raise ReviewerBusy(
            "The independent review owner changed before its action was applied."
        )
    exact = find_review_by_attempt(current, record.attempt_id)
    if exact is not record or not review_is_agreement(record):
        raise ReviewerBusy(
            "The reviewed result is no longer the exact current agreement."
        )
    if gate is not None and str(record.gate or "") != str(gate):
        raise ReviewerBusy("The reviewed gate kind no longer matches")
    if (
        gate_instance_id
        and str(record.gate_instance_id or "") != str(gate_instance_id)
    ):
        raise ReviewerBusy("The reviewed gate instance was replaced")
    from backend.models.schemas import TaskStatus

    if getattr(current, "status", None) == TaskStatus.PAUSED:
        # Temporary block only: the settled agreement stays exact and
        # reusable, and no provider call is repeated after resume.
        raise ReviewerBusy(
            "The session is paused; the settled independent review will be "
            "reused after resume."
        )
    reason = settled_review_stale_reason(current, record)
    if reason:
        raise ReviewerBusy(reason)
    if (
        owner_cursor is not None
        and owner_cursor_digest(owner_cursor) != str(record.owner_cursor_digest)
    ):
        raise ReviewerBusy(
            "The decision material changed after the independent review."
        )
    return current


def review_is_agreement(record: Optional[IndependentReviewRecord]) -> bool:
    return bool(
        record is not None
        and record.status == "settled"
        and record.outcome == "agree"
        and not str(record.stale_reason or "").strip()
    )


def review_metadata(
    record: Optional[IndependentReviewRecord],
) -> Dict[str, Any]:
    if record is None:
        return {}
    return {
        "independent_review_id": record.id,
        "reviewer_verdict": str(record.outcome or "unavailable"),
    }


def review_disclosure(record: Optional[IndependentReviewRecord]) -> str:
    if record is None:
        return ""
    issues = "; ".join(str(item) for item in (record.issues or [])[:8])
    pieces = [
        f"reviewer outcome={record.outcome or 'unavailable'}",
        str(record.reasoning or record.stale_reason or "")[:1200],
    ]
    if issues:
        pieces.append("issues: " + issues)
    return " | ".join(piece for piece in pieces if piece)


def review_question(
    *,
    text: str,
    options: List[Any],
    record: Optional[IndependentReviewRecord],
    impact: str,
) -> Any:
    from backend.models.schema_parts.gate_decisions import (
        EscalationOption,
        EscalationQuestion,
    )

    return EscalationQuestion(
        text=str(text)[:2000],
        options=[
            option if isinstance(option, EscalationOption) else EscalationOption(
                label=str(option["label"])[:200],
                description=str(option.get("description") or "")[:2000],
                action=dict(option.get("action") or {}),
            )
            for option in options
        ][:4],
        recommended=None,
        why_asking=review_disclosure(record)[:2000],
        impact_if_wrong=str(impact)[:2000],
    )


def attach_review_escalation(
    state: Any, review_id: Optional[str], escalation_id: Optional[str],
) -> None:
    if not review_id or not escalation_id:
        return
    for record in getattr(state, "independent_reviews", None) or []:
        if str(record.id) == str(review_id):
            record.escalation_id = str(escalation_id)
            return


def attach_review_audit_to_gate_record(
    state: Any,
    gate_record: Any,
    review_id: Optional[str],
    reviewer_verdict: Optional[str],
) -> Optional[IndependentReviewRecord]:
    """Attach a retained reviewer verdict to a user-answered final record."""
    if gate_record is None or not review_id:
        return None
    from backend.state import sessions

    cached = sessions.get(str(getattr(state, "id", "") or ""))
    if cached is not None and cached is not state:
        return None
    record = next(
        (
            item for item in (getattr(state, "independent_reviews", None) or [])
            if str(item.id) == str(review_id)
        ),
        None,
    )
    if record is None:
        return None
    gate_record.independent_review_id = record.id
    gate_record.reviewer_verdict = str(
        reviewer_verdict or record.outcome or "unavailable"
    )
    record.escalation_id = record.escalation_id or getattr(
        gate_record, "escalation_id", None,
    )
    return record


def attach_review_to_gate_record(
    state: Any,
    gate_record: Any,
    review_id: Optional[str],
    reviewer_verdict: Optional[str],
    *,
    gate: str = "",
    gate_instance_id: Optional[str] = None,
) -> Optional[IndependentReviewRecord]:
    """Attach one settled agree review to the action's own transaction."""
    if gate_record is None or not review_id:
        return None
    from backend.state import sessions

    cached = sessions.get(str(getattr(state, "id", "") or ""))
    if cached is not None and cached is not state:
        return None
    record = next(
        (
            item for item in (getattr(state, "independent_reviews", None) or [])
            if str(getattr(item, "id", "") or "") == str(review_id)
        ),
        None,
    )
    if record is None or not review_is_agreement(record):
        return None
    if gate and str(getattr(gate_record, "gate", "") or "") != str(gate):
        return None
    if (
        gate_instance_id
        and str(getattr(record, "gate_instance_id", "") or "")
        != str(gate_instance_id)
    ):
        return None
    gate_record.independent_review_id = record.id
    gate_record.reviewer_verdict = str(
        reviewer_verdict or record.outcome or "agree"
    )
    mark_review_applied(state, record, str(getattr(gate_record, "id", "") or ""))
    return record


def mark_review_applied(
    state: Any,
    record: Optional[IndependentReviewRecord],
    application_key: str,
) -> None:
    if record is None:
        return
    record.applied = True
    record.application_key = str(application_key or "")
    record.applied_at = utcnow()
