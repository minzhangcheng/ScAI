"""Identity-preserving in-memory state transaction for gate operations."""
from __future__ import annotations

from typing import Any, Dict

from pydantic import BaseModel


def mark_state_commit_confirmed(exc: BaseException) -> None:
    """Attach the durable outcome to an exception from the notification path."""
    setattr(exc, "_scai_durable_state_committed", True)


def durable_state_commit_confirmed(exc: BaseException | None) -> bool:
    return bool(getattr(exc, "_scai_durable_state_committed", False))


def _snapshot(value: Any, seen: Dict[int, Dict[str, Any]]) -> Dict[str, Any]:
    identity = id(value)
    if identity in seen:
        return seen[identity]
    if isinstance(value, BaseModel):
        node: Dict[str, Any] = {
            "kind": "model", "object": value, "fields": {},
        }
        seen[identity] = node
        # Pydantic stores explicit fields, private state and extras outside vars().
        node["slots"] = {
            key: _snapshot(getattr(value, key), seen)
            for key in ("__pydantic_fields_set__", "__pydantic_private__", "__pydantic_extra__")
        }
        for key, child in vars(value).items():
            node["fields"][key] = _snapshot(child, seen)
        return node
    if isinstance(value, list):
        node = {"kind": "list", "object": value, "items": []}
        seen[identity] = node
        node["items"] = [_snapshot(child, seen) for child in value]
        return node
    if isinstance(value, dict):
        node = {"kind": "dict", "object": value, "items": []}
        seen[identity] = node
        node["items"] = [
            (_snapshot(key, seen), _snapshot(child, seen))
            for key, child in value.items()
        ]
        return node
    if isinstance(value, set):
        node = {"kind": "set", "object": value, "items": []}
        seen[identity] = node
        node["items"] = [_snapshot(child, seen) for child in value]
        return node
    return {"kind": "value", "value": value}


def _restore(node: Dict[str, Any], restored: set[int]) -> Any:
    kind = node["kind"]
    if kind == "value":
        return node["value"]
    target = node["object"]
    if id(target) in restored:
        return target
    restored.add(id(target))
    if kind == "model":
        fields = {
            key: _restore(child, restored)
            for key, child in node["fields"].items()
        }
        target.__dict__.clear()
        target.__dict__.update(fields)
        for key, child in node["slots"].items():
            object.__setattr__(target, key, _restore(child, restored))
        return target
    if kind == "list":
        items = [_restore(child, restored) for child in node["items"]]
        target[:] = items
        return target
    if kind == "dict":
        target.clear()
        for key, child in node["items"]:
            target[_restore(key, restored)] = _restore(child, restored)
        return target
    if kind == "set":
        target.clear()
        target.update(_restore(child, restored) for child in node["items"])
        return target
    return target


class StateTransaction:
    """Rollback every mutable field while retaining object identities.

    Producers (rows, contexts, plans, annotation state) held outside the root
    state are restored in place, and removed/replaced list/dict members are
    reinserted as the same objects.
    """

    def __init__(self, state: Any) -> None:
        self._state = state
        self._snapshot = _snapshot(state, {})
        self._rolled_back = False

    def rollback(self, error: BaseException | None = None) -> None:
        """Restore the snapshot exactly once.

        Nested owners (a publisher that detects a bad owner and its caller's
        failure boundary) may both need to release the same transaction.  The
        second release must not undo mutations made after the first restore,
        and the durable boundary must remain the one that owns the snapshot.
        """
        if self._rolled_back or durable_state_commit_confirmed(error):
            return
        self._rolled_back = True
        _restore(self._snapshot, set())
