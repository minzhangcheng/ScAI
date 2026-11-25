"""Pause-aware ownership of the analysis tail during batch review."""
from contextlib import asynccontextmanager

from backend.agents.bioinformatics.executor_dispatch import TurnLockOwner


def tail_lock_owner(workflow):
    lock = getattr(workflow, "_pause_bioinformatics_tail_lock", None)
    if lock is None:
        return None
    owner = getattr(workflow, "_tail_lock_owner", None)
    if owner is None:
        owner = TurnLockOwner(lock)
        workflow._tail_lock_owner = owner
    return owner


async def acquire_tail_respecting_pause(workflow, state, *, owner):
    from backend.workflow.gate_protocol import pause_in_progress, wait_until_resumed

    while True:
        await owner.acquire()
        event = getattr(workflow, "_pause_event", None)
        if not pause_in_progress(workflow, state) and (event is None or event.is_set()):
            return
        owner.release()
        await wait_until_resumed(workflow, state)
        if event is not None:
            await event.wait()

@asynccontextmanager
async def release_tail_for_wait(workflow, state):
    owner = tail_lock_owner(workflow)
    if owner is None or not owner.held:
        yield
        return

    agent = getattr(workflow, "bioinformatics_agent", None)
    async def reacquire():
        await acquire_tail_respecting_pause(workflow, state, owner=owner)

    try:
        async with owner.released(reacquire=reacquire):
            if agent is not None:
                agent._pause_gate_deferred = False
            yield
    finally:
        if agent is not None and owner.held:
            agent._pause_gate_deferred = True
