"""Workflow runner service: starts and manages headless analysis workflows.

Extracted from backend/main.py to decouple lifecycle route handlers from
workflow management logic.
"""
import asyncio
import logging
import time
from collections.abc import Awaitable, Callable
from backend.models.schemas import TaskStatus
from backend.workflow.helpers import WorkflowSupersededError
from backend.state import (
    _run_tasks,
    detailed_report_tasks,
    report_workflows, sessions, workflows,
    session_access_times,
    session_has_live_gate_consumer, workflow_closing_task,
    state_lock as _state_lock,
    initializing_sessions as _initializing_sessions,
    claim_initializing_session,
    release_initializing_session,
)
from backend.services.session_store import (
    _async_save_session_under_lifecycle,
    async_save_session,
    update_session_cache as _update_session_cache,
)
from backend.services.session_lifecycle import (
    SessionGenerationError,
    SessionGoneError,
    assert_generation_writable,
    adopt_persisted_generation,
    get_lifecycle_lock,
)
from backend.utils.config_resolver import resolve_config_for_user

logger = logging.getLogger(__name__)

# In-flight report generation tasks: session_id -> asyncio.Task
_report_tasks: dict[str, asyncio.Task] = {}

# Deferred host-answer wakes started from a closing driver's done callback.
# The event loop keeps only weak references to tasks, so retain each one until
# it finishes, errors or is cancelled.
_deferred_host_answer_tasks: set[asyncio.Task] = set()


class SessionWorkflowConflictError(RuntimeError):
    """A second workflow owner was requested for one session generation."""


def _graph_owner_running(session_id: str) -> bool:
    run_task = _run_tasks.get(session_id)
    return bool(
        session_id in workflows
        or session_id in _initializing_sessions
        or (run_task is not None and not run_task.done())
        or _task_running(detailed_report_tasks, session_id)
    )


def _task_running(registry: dict[str, asyncio.Task], session_id: str) -> bool:
    task = registry.get(session_id)
    return bool(task is not None and not task.done())


def session_has_any_workflow_owner(session_id: str) -> bool:
    """Return whether analysis or either report producer owns the session."""
    return bool(
        session_id in workflows
        or session_id in report_workflows
        or session_id in _initializing_sessions
        or _task_running(_run_tasks, session_id)
        or _task_running(_report_tasks, session_id)
        or _task_running(detailed_report_tasks, session_id)
    )


async def _build_workflow_for_session(
    session_id: str,
    *,
    fail_on_missing_config: bool = True,
    owner_registry: dict | None = None,
):
    """Load state + resolve config + construct the workflow. Returns (workflow, state) or (None, state/None).

    When ``fail_on_missing_config`` is False (capture-only rebuild), missing
    config returns ``(None, state)`` without mutating status to FAILED or
    persisting a failed session. Headless runners keep the default True.
    """
    from backend.workflow import SingleCellAnalysisWorkflow

    state = sessions.get(session_id)
    if state is None:
        return None, None

    user_id = getattr(state, "user_id", "") if state else ""
    cfg = await resolve_config_for_user(user_id)
    if cfg is None:
        logger.error("No global config available for session %s; aborting workflow", session_id)
        if fail_on_missing_config:
            state.status = TaskStatus.FAILED
            state.llm_failure_info = {
                "agent": "system",
                "error": "No API key configured. Please configure your LLM API key in Settings.",
            }
            await async_save_session(session_id, state)
            return None, None
        return None, state

    # Filled after construction so state_callback can identify the workflow
    # that owns graph writes without capturing a stale state object.
    published: dict[str, object] = {}

    def _owner_is_current(owner_registry, owner, current) -> bool:
        if current is None:
            return False
        if owner_registry is not None:
            return owner is not None and owner_registry.get(session_id) is owner
        # Report-only generation never round-trips through the graph, so it
        # retains the state-object identity guard.
        return current is state

    async def message_callback(msg):
        """Append only to a live canonical state owned by this workflow."""
        from backend.utils.websocket_delivery import (
            append_durable_realtime_message,
            send_analysis_json,
            serialize_realtime_message,
        )

        async with get_lifecycle_lock(session_id):
            async with _state_lock:
                current = sessions.get(session_id)
                owner = published.get("workflow")
                if not _owner_is_current(owner_registry, owner, current):
                    return False
                append_durable_realtime_message(current, msg)
        # Headless workflows have no socket callback in the workflow object,
        # but an already-connected analysis client still owns this channel.
        # Keep the live copy (including images) separate from the durable copy.
        await send_analysis_json(
            session_id,
            serialize_realtime_message(msg, strip_binary=False),
        )
        return True

    async def state_callback(updated_state, *, force: bool = False):
        """Atomically carry history, publish the graph state, and persist it.

        Returns False when this workflow has been superseded.  A forced write
        returns True only when the disk write is acknowledged; an ordinary
        write is best-effort and reports True once the cache is current even
        when the throttled disk write was skipped.
        """
        from backend.routes.websockets import _preserve_realtime_stream

        # update_session_cache() and async_save_session() each acquire this
        # lifecycle lock themselves. Keep the complete callback transaction on
        # the same boundary, update the cache directly under state_lock, and
        # use the under-lifecycle persistence primitive to avoid re-entry.
        async with get_lifecycle_lock(session_id):
            owner = published.get("workflow")
            async with _state_lock:
                current = sessions.get(session_id)
                if not _owner_is_current(owner_registry, owner, current):
                    return False
                _preserve_realtime_stream(current, updated_state)
                if not _owner_is_current(owner_registry, owner, sessions.get(session_id)):
                    return False
                adopt_persisted_generation(updated_state)
                if not force:
                    sessions[session_id] = updated_state
                    session_access_times[session_id] = time.time()

            try:
                saved = await _async_save_session_under_lifecycle(
                    session_id, updated_state, force=force,
                )
            except BaseException as exc:
                from backend.services.state_transaction import (
                    durable_state_commit_confirmed,
                )

                if not force or not durable_state_commit_confirmed(exc):
                    raise
                # The forced write is durable: the cache must hold the exact
                # object that was written before the marked cancellation goes
                # on to the caller.
                async with _state_lock:
                    current = sessions.get(session_id)
                    if _owner_is_current(owner_registry, owner, current):
                        _preserve_realtime_stream(current, updated_state)
                        sessions[session_id] = updated_state
                        session_access_times[session_id] = time.time()
                raise
            if force:
                if saved is not True:
                    return False
                async with _state_lock:
                    current = sessions.get(session_id)
                    if not _owner_is_current(owner_registry, owner, current):
                        return False
                    _preserve_realtime_stream(current, updated_state)
                    sessions[session_id] = updated_state
                    session_access_times[session_id] = time.time()
            return True

    workflow = SingleCellAnalysisWorkflow(
        config=cfg,
        session_id=session_id,
        message_callback=message_callback,
        state_callback=state_callback,
    )
    published["workflow"] = workflow

    return workflow, state


async def _close_idle_owner(session_id, prior, *, closing) -> None:
    """Release the retired owner's resources before its replacement starts."""
    if closing is None:
        closed = await prior.close(save_runtime=False) is not False
    else:
        # An existing close owns its save/discard decision. Join it without
        # replacing its task or changing how it persists the old runtime.
        try:
            await asyncio.shield(closing)
        except asyncio.CancelledError:
            if not closing.cancelled():
                raise
        closed = prior._close_complete
    if not closed:
        # close() owns its retry and clears its registry entry when finished.
        retry = prior._close_retry_task
        if retry is not None and retry is not closing:
            await asyncio.shield(retry)
        if not prior._close_complete:
            raise RuntimeError(f"Idle workflow cleanup incomplete for {session_id}")
    async with _state_lock:
        if workflows.get(session_id) is prior:
            workflows.pop(session_id)


async def start_workflow_if_needed(
    session_id: str,
    *,
    expected_state=None,
    prepare: Callable[[], Awaitable[None]] | None = None,
    host_answer_id: str | None = None,
) -> bool:
    """Reserve one headless workflow, optionally taking over a durable host answer."""
    from backend.state import _run_tasks

    loop = asyncio.get_running_loop()
    preparation_done = loop.create_future() if prepare is not None else None
    initializing_token: object | None = None
    retirement: asyncio.Task | None = None

    async def _reserved_runner() -> None:
        try:
            if retirement is not None:
                await asyncio.shield(retirement)
                # Closing can yield to a restore, deletion or another decision.
                async with get_lifecycle_lock(session_id):
                    if (sessions.get(session_id) is not current_state
                            or session_id in workflows
                            or _run_tasks.get(session_id) is not asyncio.current_task()):
                        raise WorkflowSupersededError("Idle workflow takeover was superseded")
                    assert_generation_writable(session_id, current_state)
                    if not _host_answer_is_current(current_state, host_answer_id):
                        raise WorkflowSupersededError("Host answer changed during workflow cleanup")
            if prepare is not None:
                await prepare()
        except asyncio.CancelledError:
            if preparation_done is not None and not preparation_done.done():
                preparation_done.cancel()
            raise
        except BaseException as exc:
            if preparation_done is not None and not preparation_done.done():
                preparation_done.set_exception(exc)
            raise
        else:
            if preparation_done is not None and not preparation_done.done():
                preparation_done.set_result(None)
        await _headless_workflow_runner(
            session_id,
            initializing_token=initializing_token,
        )

    async with get_lifecycle_lock(session_id):
        async with _state_lock:
            current_state = sessions.get(session_id)
            if current_state is None or (
                expected_state is not None and current_state is not expected_state
            ):
                return False
            assert_generation_writable(session_id, current_state)
            from backend.services.plan_format import ensure_plan_writable

            ensure_plan_writable(current_state)
            report_task = _report_tasks.get(session_id)
            report_running = bool(
                session_id in report_workflows
                or (report_task is not None and not report_task.done())
                or _task_running(detailed_report_tasks, session_id)
            )
            if session_id in _initializing_sessions or report_running:
                return False
            if _task_running(_run_tasks, session_id):
                # A headless driver retains its run slot while executing its
                # own finally/close. Wake this exact receipt once that driver
                # releases the slot; an already reserved takeover needs no wake.
                prior = workflows.get(session_id)
                closing = workflow_closing_task(prior)
                if (host_answer_id is not None and closing is not None
                        and closing is not getattr(prior, "_host_answer_retirement", None)
                        and _host_answer_is_current(current_state, host_answer_id)):
                    _wake_after_closing_driver(
                        _run_tasks[session_id], session_id, current_state, host_answer_id,
                    )
                return False
            if host_answer_id is not None:
                if not _host_answer_is_current(current_state, host_answer_id):
                    return False
                prior = workflows.get(session_id)
                if prior is not None:
                    if session_has_live_gate_consumer(session_id):
                        return False
                    closing = workflow_closing_task(prior)
                    if closing is not None and closing is getattr(prior, "_host_answer_retirement", None):
                        retirement = closing
                    else:
                        if closing is None:
                            prior._restore_superseded = True
                        retirement = asyncio.create_task(
                            _close_idle_owner(session_id, prior, closing=closing),
                            name=f"host-answer-cleanup:{session_id}",
                        )
                        prior._host_answer_retirement = retirement
            if retirement is not None or session_id not in workflows:
                initializing_token = claim_initializing_session(session_id)
                # Register the handle in `_run_tasks`. That dict is the
                # process-wide proof that something is executing for this
                # session, including the build/publication gap.
                task = asyncio.create_task(
                    _reserved_runner(),
                    name=f"headless-workflow:{session_id}",
                )
                _run_tasks[session_id] = task

                def _retire_reserved_runner(done: asyncio.Task) -> None:
                    if _run_tasks.get(session_id) is done:
                        _run_tasks.pop(session_id, None)
                    if initializing_token is not None:
                        release_initializing_session(
                            session_id, initializing_token,
                        )
                    if preparation_done is not None and not preparation_done.done():
                        if done.cancelled():
                            preparation_done.cancel()
                        else:
                            exc = done.exception()
                            if exc is None:
                                preparation_done.set_result(None)
                            else:
                                preparation_done.set_exception(exc)
                    try:
                        done.result()
                    except asyncio.CancelledError:
                        pass
                    except WorkflowSupersededError:
                        logger.info("Headless reservation superseded for %s", session_id)
                    except Exception:
                        logger.exception(
                            "Reserved headless workflow failed for %s", session_id,
                        )

                task.add_done_callback(_retire_reserved_runner)
            else:
                return False

    if preparation_done is None:
        return True
    try:
        await asyncio.shield(preparation_done)
    except asyncio.CancelledError:
        current = asyncio.current_task()
        if current is not None and current.cancelling() > 0:
            # Request cancellation must not cancel the independently registered
            # workflow owner halfway through its state preparation.
            raise
        await asyncio.gather(task, return_exceptions=True)
        raise
    except BaseException:
        await asyncio.gather(task, return_exceptions=True)
        raise
    return True


def _wake_after_closing_driver(driver, session_id, state, escalation_id):
    """Register at most one wake for this driver's current durable receipt."""
    binding = (id(state), escalation_id)
    if getattr(driver, "_deferred_host_answer", None) == binding:
        return
    driver._deferred_host_answer = binding

    def wake(_done):
        if driver._deferred_host_answer != binding:
            return
        task = asyncio.create_task(start_host_answer_consumer_if_needed(
            session_id, expected_state=state, escalation_id=escalation_id,
        ))
        _deferred_host_answer_tasks.add(task)
        task.add_done_callback(_deferred_host_answer_tasks.discard)

    driver.add_done_callback(wake)


def _host_answer_is_current(state, escalation_id) -> bool:
    from backend.services.restart_intent import active_restart_intent, matching_host_answer

    intent = active_restart_intent(state)
    return bool(intent and intent.host_answer and intent.host_answer.escalation_id == escalation_id
                and matching_host_answer(state, intent))


async def start_host_answer_consumer_if_needed(session_id: str, *, expected_state, escalation_id: str) -> bool:
    try:
        return await start_workflow_if_needed(
            session_id, expected_state=expected_state, host_answer_id=escalation_id,
        )
    except (SessionGoneError, SessionGenerationError):
        return False


async def start_report_generation(
    session_id: str,
    *,
    expected_state=None,
    prepare: Callable[[], Awaitable[None]] | None = None,
    force_new_generation: bool = False,
) -> bool:
    """Report start entry: reserve the sole report slot for this generation.

    §6.8.3 — the durable record decides, the process registry only says whether
    *this* process already runs it:

    * the recorded generation already completed → start nothing and return
      ``False``; the published report is the result;
    * a ``running`` record with no active task here (the process that wrote it
      exited) → adopt that exact ``report_generation_id`` and continue it;
    * this process already runs that generation → do not start a second one.

    ``force_new_generation`` is the acceptance side of M3: the caller has
    already decided this is a *new* report request (a new partial-report
    approval after the previous report was published), so ``prepare`` replaces
    the completed generation before the task starts.  Any other work that owns
    the session is then a conflict, never a silent ``False``.

    Returns True only when this call actually started a report task.
    """
    from backend.services.restart_intent import (
        REPORT_START_ADOPT,
        REPORT_START_COMPLETED,
        report_generation_id,
        report_generation_is_stopped,
        report_generation_start_decision,
    )

    loop = asyncio.get_running_loop()
    preparation_done = loop.create_future()

    async def _reserved_runner() -> None:
        try:
            if prepare is not None:
                await prepare()
        except asyncio.CancelledError:
            if not preparation_done.done():
                preparation_done.cancel()
            raise
        except BaseException as exc:
            if not preparation_done.done():
                preparation_done.set_exception(exc)
            raise
        else:
            if not preparation_done.done():
                preparation_done.set_result(None)
        await _run_report_generation(session_id)

    # Deletion takes the same lifecycle -> state lock order. Publishing the
    # task under both prevents a post-tombstone producer that deletion could no
    # longer discover, cancel, and await.
    async with get_lifecycle_lock(session_id):
        async with _state_lock:
            current_state = sessions.get(session_id)
            if current_state is None or (
                expected_state is not None and current_state is not expected_state
            ):
                raise SessionWorkflowConflictError(
                    f"session generation changed before report start: {session_id}"
                )
            assert_generation_writable(session_id, current_state)
            if _graph_owner_running(session_id):
                raise SessionWorkflowConflictError(
                    f"analysis workflow is already active for {session_id}"
                )
            if session_id in report_workflows:
                if force_new_generation:
                    raise SessionWorkflowConflictError(
                        f"a different report workflow is already active for "
                        f"{session_id}"
                    )
                return False
            if not force_new_generation and report_generation_is_stopped(current_state):
                return False
            generation = report_generation_id(current_state)
            decision = report_generation_start_decision(current_state)
            if decision == REPORT_START_COMPLETED and not force_new_generation:
                return False
            if decision == REPORT_START_ADOPT and force_new_generation:
                raise SessionWorkflowConflictError(f"report generation {generation} is already running")
            running = _report_tasks.get(session_id)
            if running is not None and not running.done():
                if force_new_generation:
                    raise SessionWorkflowConflictError(
                        f"another report generation is already running for "
                        f"{session_id}"
                    )
                return False
            task = asyncio.create_task(
                _reserved_runner(), name=f"standalone-report:{session_id}",
            )
            _report_tasks[session_id] = task

            def _remove_own_report_task(done: asyncio.Task) -> None:
                # A deleted/restored generation may have installed a replacement
                # under the same ID before this callback gets event-loop time.
                if _report_tasks.get(session_id) is done:
                    _report_tasks.pop(session_id, None)
                try:
                    done.result()
                except asyncio.CancelledError:
                    pass
                except Exception:
                    logger.exception(
                        "Standalone report task failed for %s", session_id,
                    )

            task.add_done_callback(_remove_own_report_task)
    try:
        await asyncio.shield(preparation_done)
    except asyncio.CancelledError:
        current = asyncio.current_task()
        if current is not None and current.cancelling() > 0:
            # The producer is independently registered and now owns any state
            # transition performed by prepare(). A disconnected HTTP caller
            # must not strand RUNNING state by cancelling that owner halfway.
            raise
        # The preparation itself was cancelled (for example by deletion).
        await asyncio.gather(task, return_exceptions=True)
        if _report_tasks.get(session_id) is task:
            _report_tasks.pop(session_id, None)
        raise
    except BaseException:
        # Preparation failed inside the owned task; drain and retire it before
        # returning the same failure to the caller.
        await asyncio.gather(task, return_exceptions=True)
        if _report_tasks.get(session_id) is task:
            _report_tasks.pop(session_id, None)
        raise
    return True


async def _run_report_generation(session_id: str):
    """Run only the report generation phase, bypassing analysis rounds."""
    workflow, state = await _build_workflow_for_session(session_id)
    if workflow is None:
        return
    stale_before_registration = False
    async with _state_lock:
        if sessions.get(session_id) is not state or _graph_owner_running(session_id):
            stale_before_registration = True
        else:
            report_workflows[session_id] = workflow
    if stale_before_registration:
        workflow._restore_superseded = True
        await workflow.close(save_runtime=False)
        return
    try:
        # §6.8.2: one forced save registers the generation this task publishes.
        # A restarted run adopts the same record (same id, same started_at) and
        # never mints a second generation; the intent is not consumed here.
        from backend.services.restart_intent import (
            REPORT_START_COMPLETED,
            begin_report_generation,
            report_generation_start_decision,
        )

        if report_generation_start_decision(state) != REPORT_START_COMPLETED:
            from backend.services.session_save_receipt import require_session_write
            from backend.services.state_transaction import StateTransaction

            transaction = StateTransaction(state)
            record, created = begin_report_generation(
                state, source="standalone_report_task",
            )
            async with _state_lock:
                if sessions.get(session_id) is state:
                    state.report_generation_id = record["id"]
            if created:
                try:
                    await require_session_write(async_save_session(session_id, state, force=True))
                except BaseException as exc:
                    transaction.rollback(exc)
                    raise
        await workflow.generate_report(state, session_id)
    except WorkflowSupersededError:
        logger.info(
            "Standalone report workflow superseded by restore for %s",
            session_id,
        )
    except Exception:
        logger.exception("Report generation failed for %s", session_id)
    finally:
        # `generate_report` calls `initialize()`, which unconditionally opens an
        # aiosqlite WAL connection to the checkpoint database plus the LLM
        # manager, the settings provider and the eager agents' clients. Only
        # `close()` compacts and closes them. Leaving them open is not merely a
        # delayed reclaim: this workflow is never registered in
        # `backend.state.workflows`, so `_retire_superseded_workflow` — which
        # exists to close `_db_conn` before a restore's `apply()` renames the
        # checkpoint file into place — cannot reach it, and the orphaned
        # connection can checkpoint stale WAL frames into the restored file.
        # Mirrors `_headless_workflow_runner`'s finally.
        close_complete = False
        try:
            from backend.services.session_lifecycle import is_session_tombstoned

            close_result = await workflow.close(
                save_runtime=not is_session_tombstoned(session_id)
            )
            close_complete = close_result is not False
            if close_result is False:
                logger.warning(
                    "Report workflow cleanup remains incomplete for %s; "
                    "retaining its report-workflow owner",
                    session_id,
                )
        except Exception:
            logger.exception(
                "Report generation cleanup failed for %s", session_id
            )
        finally:
            if close_complete:
                async with _state_lock:
                    if report_workflows.get(session_id) is workflow:
                        report_workflows.pop(session_id, None)


async def _headless_workflow_runner(
    session_id: str,
    *,
    initializing_token: object | None = None,
):
    """Run the analysis workflow without a WebSocket connection (for API usage)."""
    # An import inside this function makes `_run_tasks` local for the whole
    # function. Bind it before the reservation check; otherwise a reserved
    # runner fails before reaching its first graph node.
    from backend.state import _run_tasks

    workflow = None
    try:
        workflow, state = await _build_workflow_for_session(
            session_id,
            owner_registry=workflows,
        )
        if workflow is None:
            return

        async with get_lifecycle_lock(session_id):
            assert_generation_writable(session_id, state)
            async with _state_lock:
                if (
                    sessions.get(session_id) is not state
                    or (
                        initializing_token is not None
                        and _run_tasks.get(session_id) is not asyncio.current_task()
                    )
                ):
                    raise WorkflowSupersededError(
                        f"headless workflow owner changed for {session_id}"
                    )
                workflows[session_id] = workflow
                if initializing_token is not None:
                    release_initializing_session(session_id, initializing_token)

        # One rule for resume-vs-fresh-start, shared with the WebSocket path so
        # the two cannot commit an imported session to different paths. Imported
        # locally: the helper lives in the routes layer, which must not be pulled
        # in while this service module is still being imported.
        from backend.routes.websockets import should_resume_workflow
        from backend.services.restart_intent import connection_start_action

        start_action = connection_start_action(state)
        if start_action == "hold":
            # §6.4.2: a PAUSED session (user pause, or a suspended cold intent)
            # runs nothing headless: no run(), resume() or generate_report().
            logger.info(
                "Headless connection start action=hold for %s (status=%s); "
                "not running the graph",
                session_id, state.status.value,
            )
            return
        if start_action == "resume":
            await workflow.resume(session_id, state)
        elif start_action == "report_only":
            # §6.8.3: a valid ``cold_report`` intent authorizes the report
            # phase only.  Falling through to resume() would re-enter the graph
            # instead of publishing the one report the intent names.
            await workflow.generate_report(state, session_id)
        elif start_action == "run":
            await workflow.run(state, session_id)
        elif should_resume_workflow(state):
            await workflow.resume(session_id, state)
        else:
            await workflow.run(state, session_id)
        logger.info(f"Headless workflow completed for session {session_id}")

    except WorkflowSupersededError:
        # A snapshot restore replaced the state this run was built on. The
        # restore already persisted the authoritative state; writing FAILED
        # here would overwrite exactly what it installed.
        logger.info(
            "Headless workflow superseded by a snapshot restore for session %s",
            session_id,
        )
    except Exception:
        logger.exception(f"Headless workflow failed for session {session_id}")
        # A replaced/deleted workflow must not resurrect its old state as
        # FAILED. Use the same lifecycle + workflow identity boundary as the
        # normal graph callback, then persist without re-entering either lock.
        async with get_lifecycle_lock(session_id):
            failed_state = None
            async with _state_lock:
                state = sessions.get(session_id)
                if (
                    state is None
                    or workflow is None
                    or workflows.get(session_id) is not workflow
                ):
                    logger.info(
                        "[%s] Failed workflow no longer owns the session; "
                        "skipping stale FAILED write",
                        session_id,
                    )
                else:
                    state.status = TaskStatus.FAILED
                    failed_state = state
            if failed_state is not None:
                await _async_save_session_under_lifecycle(session_id, failed_state)
    finally:
        close_complete = True
        if workflow is not None:
            try:
                close_result = await workflow.close()
                close_complete = close_result is not False
                if not close_complete:
                    logger.warning(
                        "Headless workflow cleanup remains incomplete for %s; "
                        "retaining its workflow owner",
                        session_id,
                    )
            except Exception:
                close_complete = bool(
                    getattr(workflow, "_close_complete", False)
                )
                logger.exception(
                    "Headless workflow cleanup failed for session %s", session_id
                )
        async with _state_lock:
            if initializing_token is not None:
                release_initializing_session(session_id, initializing_token)
            if close_complete and workflows.get(session_id) is workflow:
                workflows.pop(session_id, None)
            # Only clear our own handle: a later run may already have registered
            # a new one under the same session id.
            if _run_tasks.get(session_id) is asyncio.current_task():
                _run_tasks.pop(session_id, None)
