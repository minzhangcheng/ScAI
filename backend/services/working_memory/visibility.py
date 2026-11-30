"""Resolve branch ownership before ranking or rendering working-memory records."""
from __future__ import annotations

from typing import Any, Iterable

from ..lineage_visibility import record_visible_for_state


def _field(record: Any, name: str) -> Any:
    return record.get(name) if isinstance(record, dict) else getattr(record, name, None)


class MemoryVisibility:
    def __init__(self, state: Any, current_receipts: Iterable[Any] = ()) -> None:
        self.state = state
        self.receipts = {}
        self.hidden_receipt_ids = set()
        self.hidden_dispatch_ids = set()
        self.hidden_review_ids = set()
        for receipt in [*(current_receipts or ()), *(getattr(state, "code_history", None) or ())]:
            rid = _field(receipt, "id")
            if not rid:
                continue
            if self.in_scope(receipt):
                self.receipts.setdefault(rid, receipt)
            else:
                self.hidden_receipt_ids.add(rid)
        loop = getattr(state, "round_loop", None)
        for dispatch in getattr(loop, "additional_execution_dispatches", None) or ():
            if not self.in_scope(dispatch):
                self.hidden_dispatch_ids.add(dispatch.dispatch_id)
        for review in getattr(state, "batch_reviews", None) or ():
            if not self.in_scope(review):
                self.hidden_review_ids.update((review.id, review.review_attempt_id))
        self.hidden_review_ids.discard("")
        self.hidden_review_ids.discard(None)

    def in_scope(self, record: Any) -> bool:
        # Models without branch metadata predate lineage tracking. Where available,
        # their concrete receipt, dispatch or review below supplies the missing owner.
        if _field(record, "lineage_id") or _field(record, "branch_id"):
            return record_visible_for_state(record, self.state)
        return True

    def visible(self, record: Any) -> bool:
        if not self.in_scope(record):
            return False
        if _field(record, "dispatch_id") in self.hidden_dispatch_ids:
            return False
        if any(_field(record, key) in self.hidden_review_ids for key in ("review_id", "review_attempt_id")):
            return False
        refs = [
            _field(record, "execution_id"), _field(record, "source_execution_id"),
            *(_field(record, "execution_ids") or ()), *(_field(record, "evidence_execution_ids") or ()),
        ]
        return self.hidden_receipt_ids.isdisjoint(refs)

    def handoff_items(self, handoff: Any) -> list | None:
        if not self.visible(handoff):
            return None
        items = [item for item in handoff.items if self.visible(item)]
        return items if items or not handoff.items else None
