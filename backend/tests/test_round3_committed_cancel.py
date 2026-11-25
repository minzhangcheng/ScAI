"""T2 red tests: the durable commit boundary decides cancellation semantics.

Every test drives the *real* ``async_save_session`` (temporary session dir, real
lifecycle lock, real generation guard) through the *real* production callers --
``make_workflow_state_callback``, the headless ``state_callback`` built by
``workflow_runner._build_workflow_for_session``, ``mid_batch._save_owner_state``
and ``MessagingMixin._send_state_sync``.  Only the bottom layer is replaced:

* ``asyncio_tasks._get_owned_thread_executor`` -> a real single-worker executor
  whose worker is held closed, so a submitted write is provably *queued* and not
  yet started;
* ``session_store._externalize_and_write`` -> an explicit failure, to model a
  refused disk write.

The session cache is dropped before every durable assertion, so "memory agrees
with disk" is verified by re-reading ``session.json``, not by trusting the cache.

Coverage: T2-05 (a) cancel before the executor sees the write, (b) cancel while
queued in the single worker and the write then succeeds, (c) an explicit write
failure; T2-08 (``_save_owner_state``); T2-09 (WebSocket ``set_paused`` callback);
T2-10 (headless callback); and the committed-cancel success-signal contract of
``_send_state_sync``.
"""
from __future__ import annotations

import asyncio
import contextlib
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from backend.config import ensure_session_dirs
from backend.models.schemas import AnalysisState, TaskStatus
from backend.services import session_store
from backend.services.state_transaction import (
    StateTransaction,
    durable_state_commit_confirmed,
)
from backend.state import last_save_times, sessions, workflows
from backend.utils import asyncio_tasks


# --------------------------------------------------------------------------- #
# Test seams: real single-worker executor + event-loop ticker watchdog
# --------------------------------------------------------------------------- #


class _GatedExecutor(ThreadPoolExecutor):
    """A real single-worker pool whose only worker can be held occupied.

    ``hold()`` parks the worker before a save is submitted, so the write is
    *submitted to the executor* but still *queued* -- the exact window (b) of
    T2-05 requires and the one a default 8-worker pool never exposes.
    """

    def __init__(self) -> None:
        super().__init__(max_workers=1, thread_name_prefix="t2-owned-gated")
        self.submissions = 0
        self.started = threading.Event()
        self.release = threading.Event()

    def submit(self, fn, /, *args, **kwargs):  # noqa: ANN001 - mirrors stdlib
        self.submissions += 1
        return super().submit(fn, *args, **kwargs)

    def hold(self) -> None:
        def _block() -> None:
            self.started.set()
            self.release.wait(10.0)

        super().submit(_block)  # not counted: this is the occupancy itself
        if not self.started.wait(2.0):
            raise AssertionError("gated executor worker never started")


@pytest.fixture
def queued_owned_executor(monkeypatch):
    """Route ``run_in_owned_thread`` to one already-occupied worker."""
    executor = _GatedExecutor()
    monkeypatch.setattr(
        asyncio_tasks, "_get_owned_thread_executor", lambda: executor,
    )
    executor.hold()
    try:
        yield executor
    finally:
        executor.release.set()
        executor.shutdown(wait=True)


async def _tick_until(
    predicate, *, what: str, timeout: float = 5.0, abort: asyncio.Task | None = None,
) -> int:
    """Event-loop ticker watchdog: pump the loop until ``predicate`` holds.

    Ticks ``sleep(0)`` instead of sleeping on a timer so a loop that stops
    advancing fails the test with the reason instead of hanging the suite.
    ``abort`` makes a save that finished (or failed) before reaching the seam
    report its own exception instead of spinning until the deadline.
    """
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    ticks = 0
    while not predicate():
        if abort is not None and abort.done():
            abort.result()  # surfaces the save's own failure
            raise AssertionError(f"save finished before {what}")
        if loop.time() >= deadline:
            raise AssertionError(f"event loop never reached {what} ({ticks} ticks)")
        await asyncio.sleep(0)
        ticks += 1
    return ticks


class _LoopTicker:
    """Counts event-loop turns while a queued write is pending.

    If a save blocks the loop instead of merely occupying a worker, ``ticks``
    stops moving and ``_tick_until`` reports it.  It also makes "the
    cancellation was delivered while the write was still queued" deterministic:
    we only release the worker after the loop has turned a few times.
    """

    def __init__(self) -> None:
        self.ticks = 0
        self._task: asyncio.Task | None = None

    async def __aenter__(self) -> "_LoopTicker":
        async def _spin() -> None:
            while True:
                await asyncio.sleep(0)
                self.ticks += 1

        self._task = asyncio.create_task(_spin())
        return self

    async def __aexit__(self, *_exc) -> None:
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task


async def _let_cancellation_be_delivered(ticker: _LoopTicker) -> None:
    observed = ticker.ticks
    await _tick_until(
        lambda: ticker.ticks - observed >= 5,
        what="the deferred cancellation to be delivered while the write is queued",
    )


def _state(
    session_id: str,
    *,
    status: TaskStatus = TaskStatus.RUNNING,
    name: str = "before",
) -> AnalysisState:
    """A real AnalysisState plus the real on-disk session directories."""
    ensure_session_dirs(session_id)
    return AnalysisState(
        id=session_id,
        user_id="owner",
        status=status,
        plan_format="text",
        name=name,
    )


def _seed_durable(state: AnalysisState) -> None:
    """Write the baseline through the synchronous (executor-free) entrypoint."""
    session_store.save_session_to_disk(state.id, state)


def _reload_after_dropping_cache(session_id: str) -> AnalysisState:
    sessions.pop(session_id, None)
    restored = session_store.load_session_from_disk(session_id)
    assert restored is not None, "session.json was not readable after the save"
    return restored


# --------------------------------------------------------------------------- #
# T2-05: the three cancellation windows of a forced save
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_t2_05a_cancel_before_the_executor_sees_the_write_rolls_back(
    monkeypatch,
):
    """(a) Not submitted: the transaction rolls back and the disk is untouched."""
    session_id = "t2-05a-before-submit"
    state = _state(session_id, name="before")
    monkeypatch.setitem(sessions, session_id, state)
    _seed_durable(state)
    assert session_store.load_session_from_disk(session_id).name == "before"

    def _executor_must_not_be_reached():
        raise AssertionError(
            "the save reached the owned executor after the caller was cancelled"
        )

    monkeypatch.setattr(
        asyncio_tasks, "_get_owned_thread_executor", _executor_must_not_be_reached,
    )

    transaction = StateTransaction(state)
    state.name = "uncommitted"
    state.status = TaskStatus.PAUSED

    # Cancelled before its first step: run_in_executor is never called, which is
    # exactly "not yet submitted" (queued-in-executor is *not* this case).
    saving = asyncio.create_task(
        session_store.async_save_session(session_id, state, force=True),
    )
    saving.cancel()

    with pytest.raises(asyncio.CancelledError) as raised:
        await asyncio.wait_for(saving, 5)
    assert durable_state_commit_confirmed(raised.value) is False

    transaction.rollback(raised.value)
    assert state.name == "before"
    assert state.status is TaskStatus.RUNNING

    restored = _reload_after_dropping_cache(session_id)
    assert restored.name == "before"
    assert restored.status is TaskStatus.RUNNING


@pytest.mark.asyncio
async def test_t2_05b_cancel_while_queued_in_the_single_worker_still_commits(
    monkeypatch, queued_owned_executor,
):
    """(b) Queued in the single worker, then the write succeeds: no rollback."""
    session_id = "t2-05b-queued"
    state = _state(session_id, name="before")
    monkeypatch.setitem(sessions, session_id, state)
    _seed_durable(state)
    # A completed baseline write must not suppress the later save's bookkeeping.
    last_save_times.pop(session_id, None)

    transaction = StateTransaction(state)
    state.name = "committed"
    state.status = TaskStatus.PAUSED

    async with _LoopTicker() as ticker:
        saving = asyncio.create_task(
            session_store.async_save_session(session_id, state, force=True),
        )
        await _tick_until(
            lambda: queued_owned_executor.submissions >= 1,
            what="the write to be submitted to the single worker",
            abort=saving,
        )
        # Submitted, still queued: the worker is occupied, so nothing is on disk
        # and the caller is still waiting.
        assert not saving.done()
        assert session_store.load_session_from_disk(session_id).name == "before"

        saving.cancel()
        await _let_cancellation_be_delivered(ticker)
        assert not saving.done(), "the save returned before its queued write finished"

        queued_owned_executor.release.set()
        with pytest.raises(asyncio.CancelledError) as raised:
            await asyncio.wait_for(saving, 5)

    commit_exc = raised.value
    assert durable_state_commit_confirmed(commit_exc) is True
    # A committed save records completion exactly like an uncancelled one.
    assert session_id in last_save_times

    # The marked cancellation makes the caller's rollback a no-op.
    transaction.rollback(commit_exc)
    assert state.name == "committed"
    assert state.status is TaskStatus.PAUSED

    restored = _reload_after_dropping_cache(session_id)
    assert restored.name == "committed"
    assert restored.status is TaskStatus.PAUSED


@pytest.mark.asyncio
async def test_t2_05c_explicit_write_failure_rolls_back_and_keeps_the_disk(
    monkeypatch,
):
    """(c) The disk writer refuses: rollback, no commit mark, disk unchanged."""
    session_id = "t2-05c-write-refused"
    state = _state(session_id, name="before")
    monkeypatch.setitem(sessions, session_id, state)
    _seed_durable(state)

    def _refuse(*_args, **_kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(session_store, "_externalize_and_write", _refuse)

    transaction = StateTransaction(state)
    state.name = "uncommitted"

    with pytest.raises(OSError, match="disk full") as raised:
        await session_store.async_save_session(session_id, state, force=True)
    assert durable_state_commit_confirmed(raised.value) is False

    transaction.rollback(raised.value)
    assert state.name == "before"

    restored = _reload_after_dropping_cache(session_id)
    assert restored.name == "before"


@pytest.mark.asyncio
async def test_t2_05c_queued_write_failure_after_cancel_rolls_back(
    monkeypatch, queued_owned_executor,
):
    """Queued + cancelled + the write fails: still a rollback, never a commit."""
    session_id = "t2-05c-queued-refused"
    state = _state(session_id, name="before")
    monkeypatch.setitem(sessions, session_id, state)
    _seed_durable(state)

    write_ran = threading.Event()

    def _refuse(*_args, **_kwargs):
        write_ran.set()
        raise OSError("disk full")

    monkeypatch.setattr(session_store, "_externalize_and_write", _refuse)

    transaction = StateTransaction(state)
    state.name = "uncommitted"

    async with _LoopTicker() as ticker:
        saving = asyncio.create_task(
            session_store.async_save_session(session_id, state, force=True),
        )
        await _tick_until(
            lambda: queued_owned_executor.submissions >= 1,
            what="the write to be submitted to the single worker",
            abort=saving,
        )
        saving.cancel()
        await _let_cancellation_be_delivered(ticker)
        queued_owned_executor.release.set()
        with pytest.raises(asyncio.CancelledError) as raised:
            await asyncio.wait_for(saving, 5)

    assert write_ran.is_set(), "the queued write never reached the disk writer"
    assert durable_state_commit_confirmed(raised.value) is False

    transaction.rollback(raised.value)
    assert state.name == "before"

    restored = _reload_after_dropping_cache(session_id)
    assert restored.name == "before"


# --------------------------------------------------------------------------- #
# T2-08: mid_batch._save_owner_state must not wrap a committed cancellation
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_t2_08_owner_state_raises_the_marked_cancellation_not_runtime_error(
    monkeypatch, queued_owned_executor,
):
    from backend.workflow.agent_nodes.mid_batch import _save_owner_state

    session_id = "t2-08-owner-state"
    state = _state(session_id, status=TaskStatus.WAITING_INPUT, name="parked")
    monkeypatch.setitem(sessions, session_id, state)
    _seed_durable(state)

    state.name = "answer-applied"
    transaction = StateTransaction(state)

    async with _LoopTicker() as ticker:
        saving = asyncio.create_task(
            _save_owner_state(
                state, "the mid-batch cursor could not be saved",
            ),
        )
        await _tick_until(
            lambda: queued_owned_executor.submissions >= 1,
            what="the owner-state write to be submitted",
            abort=saving,
        )
        saving.cancel()
        await _let_cancellation_be_delivered(ticker)
        queued_owned_executor.release.set()
        with pytest.raises(asyncio.CancelledError) as raised:
            await asyncio.wait_for(saving, 5)

    # The wrapper must neither translate the cancellation into its RuntimeError
    # nor drop the durable-commit mark.
    assert not isinstance(raised.value, RuntimeError)
    assert durable_state_commit_confirmed(raised.value) is True

    transaction.rollback(raised.value)
    assert state.name == "answer-applied"
    assert sessions[session_id] is state

    restored = _reload_after_dropping_cache(session_id)
    assert restored.name == "answer-applied"


# --------------------------------------------------------------------------- #
# T2-09: the WebSocket callback keeps the state it committed (set_paused)
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_t2_09_websocket_set_paused_callback_keeps_paused_after_cancel(
    monkeypatch, queued_owned_executor,
):
    from backend.routes import websockets
    from backend.routes.websocket_parts import analysis_connection
    from backend.state import get_session_lock

    session_id = "t2-09-ws-callback"
    state = _state(session_id, status=TaskStatus.RUNNING, name="paused-on-disk")
    _seed_durable(state)

    analysis_connection.bind_facade(websockets)
    owner = SimpleNamespace(session_id=session_id)
    monkeypatch.setitem(workflows, session_id, owner)
    # A stale cached copy the production callback must replace with the committed
    # object, not restore fields on.
    stale = state.model_copy(deep=True)
    monkeypatch.setitem(sessions, session_id, stale)

    write_state = analysis_connection.make_workflow_state_callback(
        session_id, lambda: owner, get_session_lock(session_id),
    )

    async with _LoopTicker() as ticker:
        saving = asyncio.create_task(
            write_state(state, set_paused=True, force=True),
        )
        await _tick_until(
            lambda: queued_owned_executor.submissions >= 1,
            what="the websocket forced write to be submitted",
            abort=saving,
        )
        assert not saving.done()
        saving.cancel()
        await _let_cancellation_be_delivered(ticker)
        queued_owned_executor.release.set()
        with pytest.raises(asyncio.CancelledError) as raised:
            await asyncio.wait_for(saving, 5)

    assert durable_state_commit_confirmed(raised.value) is True
    # prior_status must not be restored over the committed PAUSED state.
    assert state.status is TaskStatus.PAUSED
    # ... and the success path's cache publication must still have run.
    assert sessions[session_id] is state

    restored = _reload_after_dropping_cache(session_id)
    assert restored.status is TaskStatus.PAUSED


# --------------------------------------------------------------------------- #
# T2-10: the headless callback publishes the exact object it wrote
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_t2_10_headless_callback_caches_the_object_that_reached_disk(
    monkeypatch, queued_owned_executor,
):
    import backend.workflow as workflow_module
    from backend.services import workflow_runner

    session_id = "t2-10-headless-callback"
    cached = _state(session_id, status=TaskStatus.RUNNING, name="before")
    _seed_durable(cached)
    committed = cached.model_copy(deep=True)
    committed.name = "headless-committed"

    class _WorkflowShell:
        def __init__(self, config, session_id, message_callback=None, state_callback=None):
            self.session_id = session_id
            self.message_callback = message_callback
            self.state_callback = state_callback

    monkeypatch.setitem(sessions, session_id, cached)
    monkeypatch.setattr(
        workflow_runner, "resolve_config_for_user",
        AsyncMock(return_value=SimpleNamespace(max_rounds=3)),
    )
    monkeypatch.setattr(workflow_module, "SingleCellAnalysisWorkflow", _WorkflowShell)
    workflow, current = await workflow_runner._build_workflow_for_session(
        session_id, owner_registry=workflows,
    )
    assert current is cached
    monkeypatch.setitem(workflows, session_id, workflow)

    async with _LoopTicker() as ticker:
        saving = asyncio.create_task(workflow.state_callback(committed, force=True))
        await _tick_until(
            lambda: queued_owned_executor.submissions >= 1,
            what="the headless forced write to be submitted",
            abort=saving,
        )
        # A forced headless write publishes the cache only after the write.
        assert sessions[session_id] is cached
        saving.cancel()
        await _let_cancellation_be_delivered(ticker)
        queued_owned_executor.release.set()
        with pytest.raises(asyncio.CancelledError) as raised:
            await asyncio.wait_for(saving, 5)

    assert durable_state_commit_confirmed(raised.value) is True
    # The cached session object is the very instance that was written to disk.
    assert sessions[session_id] is committed

    restored = _reload_after_dropping_cache(session_id)
    assert restored.name == "headless-committed"


# --------------------------------------------------------------------------- #
# Committed-cancel success semantics: _send_state_sync still signals
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_committed_cancel_still_runs_the_state_sync_success_signal(
    monkeypatch, queued_owned_executor,
):
    """A confirmed commit runs the success-path publish before re-raising."""
    import backend.workflow as workflow_module
    from backend.services import workflow_runner
    from backend.workflow.messaging import MessagingMixin

    session_id = "t2-signal-after-commit"
    cached = _state(session_id, status=TaskStatus.WAITING_INPUT, name="before")
    _seed_durable(cached)
    committed = cached.model_copy(deep=True)
    committed.name = "final-report-ready"

    class _WorkflowShell:
        def __init__(self, config, session_id, message_callback=None, state_callback=None):
            self.session_id = session_id
            self.message_callback = message_callback
            self.state_callback = state_callback

    monkeypatch.setitem(sessions, session_id, cached)
    monkeypatch.setattr(
        workflow_runner, "resolve_config_for_user",
        AsyncMock(return_value=SimpleNamespace(max_rounds=3)),
    )
    monkeypatch.setattr(workflow_module, "SingleCellAnalysisWorkflow", _WorkflowShell)
    owner, _ = await workflow_runner._build_workflow_for_session(
        session_id, owner_registry=workflows,
    )
    monkeypatch.setitem(workflows, session_id, owner)

    published = []

    async def record_message(message):
        published.append(message)

    workflow = MessagingMixin()
    workflow.session_id = session_id
    workflow.state_callback = owner.state_callback
    workflow.message_callback = record_message

    async with _LoopTicker() as ticker:
        sending = asyncio.create_task(
            workflow._send_state_sync(
                committed, "integrated_report_published", raise_on_save_error=True,
            ),
        )
        await _tick_until(
            lambda: queued_owned_executor.submissions >= 1,
            what="the state-sync forced write to be submitted",
            abort=sending,
        )
        sending.cancel()
        await _let_cancellation_be_delivered(ticker)
        queued_owned_executor.release.set()
        with pytest.raises(asyncio.CancelledError) as raised:
            await asyncio.wait_for(sending, 5)

    assert durable_state_commit_confirmed(raised.value) is True
    # The client never receives the HTTP response, but the success-path signal
    # (the state_sync publish) must still reach the live channel.
    assert [message.type for message in published] == ["state_sync"]
    assert published[0].content["change_type"] == "integrated_report_published"
    assert sessions[session_id] is committed

    restored = _reload_after_dropping_cache(session_id)
    assert restored.name == "final-report-ready"


def test_cancellation_handlers_pass_exception_to_rollback():
    import ast
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    bad = []
    for folder in ("routes", "workflow", "agents"):
        for path in (root / folder).rglob("*.py"):
            for handler in ast.walk(ast.parse(path.read_text())):
                if not isinstance(handler, ast.ExceptHandler) or not handler.type:
                    continue
                exceptions = ast.unparse(handler.type)
                if "CancelledError" not in exceptions and "BaseException" not in exceptions:
                    continue
                nodes = list(handler.body)
                while nodes:
                    node = nodes.pop()
                    if isinstance(node, (ast.Try, ast.ExceptHandler, ast.FunctionDef, ast.AsyncFunctionDef)):
                        continue
                    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                        if node.func.attr == "rollback" and not (node.args or node.keywords):
                            bad.append(f"{path.relative_to(root)}:{node.lineno}")
                    nodes.extend(ast.iter_child_nodes(node))
    assert not bad, "Cancellation can roll back a committed write: " + ", ".join(sorted(bad))
