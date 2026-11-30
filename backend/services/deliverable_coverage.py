"""Trace approved checklist references to the producing plan and dispatch."""
from __future__ import annotations

from collections import Counter
import hashlib
import html
import json

from .execution_evidence import execution_is_current_receipt
from .lineage_visibility import current_lineage_id, record_visible_for_state


REF_KIND = {"figure": "figure", "table": "table", "method": "execution_receipt"}


def approved_deliverables(plan):
    return [item.model_dump(mode="json") for item in getattr(plan, "deliverables", ())]


def normalize_coverage(raw):
    """Retain bounded Co-PI claims only. The host computes every verdict separately."""
    if not isinstance(raw, list):
        return []
    rows = []
    for item in raw[:40]:
        if not isinstance(item, dict) or item.get("status") not in ("done", "missing", "not_applicable"):
            continue
        refs = []
        supplied = item.get("refs", [])
        if not isinstance(supplied, list) or len(supplied) > 12:
            supplied = [None]
        for ref in supplied:
            if not isinstance(ref, dict):
                refs.append({})
                continue
            refs.append({key: str(ref.get(key) or "")[:160] for key in (
                "id", "type", "origin", "inherited_from_batch_id",
            )})
        rows.append({"deliverable_id": str(item.get("deliverable_id") or "")[:80],
                     "status": item["status"], "refs": refs})
    return rows


def _artifact_sources(state, plan, dispatch_id):
    """Build an inventory exclusively from host-stamped, visible records."""
    dispatches = {
        row.dispatch_id: row for row in state.round_loop.additional_execution_dispatches
        if record_visible_for_state(row, state) and row.plan_id in {plan.id, plan.revision_of} and row.plan_version == row.plan_id
    }
    target = dispatches.get(dispatch_id)
    if target is None or target.plan_id != plan.id:
        return {}, set(), {}
    # Crossing a dispatch is allowed only for a source captured by the branch
    # restorer for this same approved version. A generic visible round is insufficient.
    inherited = {
        (b.get("dispatch_id"), b.get("lineage_id"), b.get("round_number"))
        for b in state.inherited_record_bindings or ()
        if b.get("kind") == "dispatch" and b.get("plan_id") == plan.id
        and b.get("lineage_id") != current_lineage_id(state)
    }
    # On a normal revision (without restoring a snapshot), the immutable
    # predecessor and its accepted review can also establish provenance.
    # Restrict this route to the same promised item and its verified source.
    reviewed_refs = {}
    for review in state.batch_reviews:
        source = dispatches.get(review.dispatch_id)
        if (source is None or source.dispatch_id == dispatch_id
                or source.plan_id != review.plan_id or source.round_number != review.round_number
                or not record_visible_for_state(review, state) or review.review_status != "completed"
                or review.origin == "proposal_rewrite"
                or not (plan.revision_of == source.plan_id or
                        (target.review_id and target.review_id in {review.id, review.review_attempt_id}))):
            continue
        for row in (review.deliverable_coverage or {}).get("rows", []):
            if row.get("status") != "done" or not row.get("refs_verified"):
                continue
            for ref in row.get("refs", []):
                if ref.get("verified") and ref.get("origin") in ("", "current_batch"):
                    key = (source.dispatch_id, ref.get("type"), ref.get("id"))
                    reviewed_refs.setdefault(key, set()).add((row["deliverable_id"], row["kind"], row["text"]))
    eligible = {}
    ambiguous = set()
    for kind, records in (("figure", state.publication_figures), ("table", state.publication_tables),
                          ("execution_receipt", state.code_history)):
        for item in records:
            dispatch = dispatches.get(item.dispatch_id)
            if (dispatch is None or item.plan_id != dispatch.plan_id or not record_visible_for_state(item, state)
                    or item.round_number != dispatch.round_number
                    or (getattr(item, "inherited_from_lineage_id", None) or item.lineage_id) != dispatch.lineage_id):
                continue
            if kind == "execution_receipt":
                if not execution_is_current_receipt(item, plan_id=dispatch.plan_id):
                    continue
            elif not item.is_current or item.producer_status != "published":
                continue
            inherited_key = (dispatch.dispatch_id, dispatch.lineage_id, dispatch.round_number)
            if dispatch.dispatch_id != dispatch_id and inherited_key not in inherited:
                if (dispatch.dispatch_id, kind, item.id) not in reviewed_refs:
                    continue
            key = (kind, item.id)
            if key in eligible:
                ambiguous.add(key)
            eligible[key] = dispatch.dispatch_id
    for key in ambiguous:
        del eligible[key]
    return eligible, {key for key, owner in eligible.items() if owner == dispatch_id}, reviewed_refs


def build_deliverable_coverage(state, plan, dispatch_id, claims):
    if plan is None:
        return {}
    snapshot = next((p for p in (getattr(state, "plan_versions", ()) or ())
                     if p.id == plan.id and p.status == "approved"), plan)
    if snapshot.status != "approved":
        return {}
    checklist = approved_deliverables(snapshot)
    if not checklist:
        return {}
    sources, produced, reviewed_refs = _artifact_sources(state, plan, dispatch_id)
    proposals = normalize_coverage(claims)
    by_id = {r["deliverable_id"]: r for r in proposals}
    occurrences = Counter(r["deliverable_id"] for r in proposals)
    used = set()
    rows = []
    for item in checklist:
        did = item["id"]
        proposal = by_id.get(did, {})
        judgement = proposal.get("status", "absent") if occurrences[did] <= 1 else "ambiguous"
        refs = proposal.get("refs", []) if judgement == "done" else []
        checked = []
        keys = set()
        for ref in refs:
            key = (ref.get("type"), ref.get("id"))
            owner = sources.get(key)
            inherited = ref.get("origin") == "inherited"
            origin_ok = (
                owner != dispatch_id and owner == ref.get("inherited_from_batch_id")
                if inherited else owner == dispatch_id and ref.get("origin") in ("", "current_batch")
                and not ref.get("inherited_from_batch_id")
            )
            prior_items = reviewed_refs.get((owner, *key))
            if inherited and prior_items and (did, item["kind"], item["text"]) not in prior_items:
                origin_ok = False
            valid = bool(owner and key[0] == REF_KIND[item["kind"]] and origin_ok
                         and key not in keys and key not in used)
            checked.append({**ref, "verified": valid})
            keys.add(key)
        verified = bool(checked) and all(ref["verified"] for ref in checked)
        status = "not_applicable" if judgement == "not_applicable" else "done" if verified else "missing"
        if verified:
            used.update(keys)
        rows.append({"deliverable_id": did, "kind": item["kind"], "text": item["text"],
                     "status": status, "copi_status": judgement, "judged_by": "Co-PI" if proposal else None,
                     "refs": checked, "refs_verified": verified})
    counts = {key: sum(row["status"] == key for row in rows) for key in ("done", "missing", "not_applicable")}
    unlisted = sorted(produced - used)
    counts["unlisted"] = len(unlisted)
    review_key = hashlib.sha256(json.dumps(
        [plan.id, dispatch_id, sorted(sources.items()), checklist], sort_keys=True
    ).encode()).hexdigest()
    return {"plan_id": plan.id, "dispatch_id": dispatch_id, "rows": rows, "counts": counts,
            "unlisted": [{"type": k, "id": rid} for k, rid in unlisted[:40]], "review_key": review_key}


def missing_deliverables(coverage, acknowledged=()):
    return ["Missing approved deliverable [" + row["deliverable_id"] + "]: " + row["text"]
            for row in coverage.get("rows", ()) if row["status"] == "missing"
            and not any(f"[{row['deliverable_id']}]" in str(note) for note in acknowledged)]


def coverage_report(state):
    """Use the latest effective close for each dispatch, including its recorded gaps."""
    by_dispatch = {}
    for review in getattr(state, "batch_reviews", ()) or ():
        if (review.control_action == "close_review" and review.review_status == "completed"
                and review.origin != "proposal_rewrite" and record_visible_for_state(review, state)
                and getattr(review, "deliverable_coverage", None)):
            by_dispatch[review.dispatch_id] = review.deliverable_coverage
    if not by_dispatch:
        return ""

    def label(value):
        return html.escape(" ".join(str(value).split()))

    lines = ["## Plan deliverables", "Reference checks establish traceability. Co-PI judges completion."]
    for dispatch_id, result in by_dispatch.items():
        counts = result.get("counts") or {}
        if any(key not in counts for key in ("done", "missing", "not_applicable", "unlisted")):
            lines.append(f"- Dispatch {label(dispatch_id)}: checklist counts unavailable in this review.")
            continue
        lines.extend(["", f"**Plan {label(result['plan_id'])}, dispatch {label(dispatch_id)}**",
                      " · ".join(f"{key}: {counts[key]}" for key in ("done", "missing", "not_applicable", "unlisted"))])
        for row in result.get("rows", ()):
            suffix = " (references verified; completion judged by Co-PI)" if row["status"] == "done" else ""
            lines.append(f"- {label(row['deliverable_id'])} — {label(row['text'])}: {row['status']}{suffix}")
    return "\n".join(lines)
