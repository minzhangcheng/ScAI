"""Check the workflow lock order during tests, before a bad acquisition blocks."""
import asyncio
import os
from weakref import WeakKeyDictionary


_ORDER = ("receipt", "tail", "turn", "session", "lifecycle")
_held = WeakKeyDictionary()


class LockOrderViolation(RuntimeError):
    pass


class _OrderedLock(asyncio.Lock):
    def __init__(self, name):
        super().__init__()
        self.name = name
        self.rank = _ORDER.index(name)
        self._holding_task = None

    async def acquire(self):
        task = asyncio.current_task()
        for lock in _held.get(task, ()):
            if lock is self or lock.rank > self.rank:
                raise LockOrderViolation(f"holding {lock.name}, requested {self.name}")
        await super().acquire()
        _held.setdefault(task, []).append(self)
        self._holding_task = task
        return True

    def release(self):
        super().release()
        # asyncio permits the acquiring task to hand off release to a caller.
        # Clear the recorded acquirer's stack even for that case.
        held = _held[self._holding_task]
        held.remove(self)
        if not held:
            del _held[self._holding_task]
        self._holding_task = None


def workflow_lock(name: str) -> asyncio.Lock:
    if os.environ.get("SCAI_LOCK_ORDER_CHECK") == "1":
        return _OrderedLock(name)
    return asyncio.Lock()
