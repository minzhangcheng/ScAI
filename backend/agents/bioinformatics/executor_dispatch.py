"""Stable cross-cutting contract for autonomous tool dispatch."""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Awaitable, Callable, Mapping


class TurnLockOwner:
    """Per-task ownership of the workflow's executor turn lock.

    ``run_turn_loop`` cannot wrap a turn in ``async with lock``: an annotation
    callback may hand the lock to a nested supplementary executor or to
    ``pause()``, and the unconditional ``release()`` of a context manager would
    then release *that* task's lock.  The owner records whether this task holds
    the lock right now.  ``released()`` is the only place a turn yields it, and
    it takes it back only when the same task still owns the right to.
    """

    def __init__(self, lock, agent: Any = None):
        self._lock = lock
        self._agent = agent
        self._held = False

    @property
    def held(self) -> bool:
        return self._held

    async def acquire(self) -> None:
        if self._held:
            return
        await self._lock.acquire()
        self._held = True
        if self._agent is not None:
            self._agent._pause_turn_active = True

    def release(self) -> None:
        if not self._held:
            return
        self._held = False
        if self._agent is not None:
            self._agent._pause_turn_active = False
        self._lock.release()

    @asynccontextmanager
    async def released(self, *, reacquire=None):
        """Temporarily yield the lock, then take it back only if still ours."""
        acquire = reacquire or self.acquire
        was_held = self._held
        self.release()
        try:
            yield
        except asyncio.CancelledError:
            # The task is unwinding; never take the lock back from the nested
            # executor or pause() that may hold it now.
            raise
        except BaseException:
            if was_held and not self._held:
                await acquire()
            raise
        else:
            if was_held and not self._held:
                await acquire()


def tool_call_descriptor(tool_call: Any, index: int) -> dict:
    """The bounded, replayable identity of one call in an assistant reply."""
    return {
        "id": str(getattr(tool_call, "id", "") or ""),
        "name": str(getattr(tool_call, "name", "") or ""),
        "arguments": dict(getattr(tool_call, "arguments", None) or {}),
        "index": int(index),
    }


class DispatchStatus(Enum):
    LEGACY_HANDLER = "legacy_handler"
    HANDLED = "handled"
    REJECTED = "rejected"
    ERROR = "error"


class ToolAction(Enum):
    CONTINUE = "continue"
    BREAK = "break"
    PARK = "park"


@dataclass
class ToolRuntime:
    """Mutable state shared by one response's family handlers."""

    agent: Any
    state: Any
    messages: list
    analysis_log: list
    step_count: int
    agent_reasoning: str | None
    planning_stage: str
    review_callback: Any
    step_figures: list
    all_figures: list
    all_findings: list
    mechanism_programs: list
    annotation_completed: bool
    annotation_retry_required: bool
    annotation_retry_attempts: int
    consecutive_errors: int
    total_errors: int
    figures_rendered: int
    evidence_gate_degraded: bool
    evidence_gate_findings: list
    reported_evidence_ids: list
    accepted_finding_records: list
    mechanism_programs_registered: bool
    completed: bool
    plan_revision_needed: bool
    plan_revision_context: dict
    has_substantive_work: bool = False
    has_figure_work: bool = False
    has_register_score: bool = False
    save_checkpoint: Any = None
    supervisor_callback: Any = None
    max_consecutive_errors: int = 5
    max_total_errors: int = 50
    executor_run_kind: str = "ordinary"
    executor_run_scope_id: Any = None
    executor_settlement_scope_id: Any = None
    supplementary_request_id: Any = None
    attempt_execution_ids: list = field(default_factory=list)
    pending_dispatch: dict | None = None
    resolved_adata_source_context: dict = field(default_factory=dict)
    figure_followup_scope: dict | None = None
    annotation_failure_reason: str = ""
    pending_mid_batch_escalation: dict | None = None
    park_tool_call_id: str = ""
    park_tool_index: int = -1
    # The turn lock owner and its pause-gate awaitable are installed by
    # ``run_turn_loop``; handlers that cross a human boundary use them to yield
    # the lock without releasing a nested executor's lock.
    turn_lock_owner: Any = None
    pause_gate: Any = None
    # The complete assistant reply and this handler's position in it, so the
    # annotation checkpoint can record the unexecuted suffix exactly.
    response_tool_calls: list = field(default_factory=list)
    tool_index: int = -1
    # Set by ``handle_annotate_clusters`` only when the confirmed labels were
    # written into the kernel in this dispatch.
    annotation_written: bool = False
    # Deferred Stage 1 instruction: appended once the reply's tool results are
    # complete so the transcript stays a valid paired tool exchange.
    stage1_annotation_complete_pending: bool = False


@dataclass(frozen=True)
class ToolDispatchResult:
    status: DispatchStatus
    tool_name: str
    content: str = ""
    value: Any = None


@dataclass
class ToolDispatchContext:
    messages: list
    known_tool_names: frozenset[str]
    logger: Any
    handlers: Mapping[str, Callable[[Any], Awaitable[Any]]] = field(
        default_factory=dict
    )
    propagate_exceptions: tuple[type[BaseException], ...] = ()
    error_formatter: Callable[[BaseException], str] = str
    allowed_tool_names: frozenset[str] | None = None


def parse_error_message(tool_call) -> str:
    return (
        f"ERROR: failed to parse arguments JSON for tool '{tool_call.name}': "
        f"{tool_call.parse_error}. Raw arguments: {tool_call.raw_arguments!r}. "
        "Please retry the call with a valid JSON arguments object."
    )


def unknown_tool_message(tool_name: str, known_tool_names: frozenset[str]) -> str:
    known = ", ".join(sorted(known_tool_names))
    return (
        f"ERROR: Unknown tool '{tool_name}'. This tool does not exist. "
        f"Available tools: {known}. Please retry using one of the available tools."
    )


def append_tool_message(context: ToolDispatchContext, tool_call, content: str) -> None:
    context.messages.append(
        {"role": "tool", "tool_call_id": tool_call.id, "content": content}
    )


async def dispatch_tool(context: ToolDispatchContext, tool_call) -> ToolDispatchResult:
    """Apply invariant dispatch behavior, then call an installed family handler.

    A known tool without an installed handler is deliberately returned to the
    historical branch chain. This sentinel lets the turn-loop owner migrate
    handlers one family at a time without changing transcript behavior.
    """
    from ...workflow.helpers import WorkflowSupersededError, WorkflowTerminatedError

    tool_name = tool_call.name
    if (
        context.allowed_tool_names is not None
        and tool_name not in context.allowed_tool_names
    ):
        content = (
            f"ERROR: Tool '{tool_name}' is not available in this execution scope. "
            "Use only the tools listed for the current task."
        )
        context.logger.warning(
            "[Bioinformatics] Tool '%s' denied by run-kind allowlist",
            tool_name,
        )
        append_tool_message(context, tool_call, content)
        return ToolDispatchResult(DispatchStatus.REJECTED, tool_name, content)
    if tool_call.parse_error:
        content = parse_error_message(tool_call)
        context.logger.warning("[Bioinformatics] %s", content)
        append_tool_message(context, tool_call, content)
        return ToolDispatchResult(DispatchStatus.REJECTED, tool_name, content)

    handler = context.handlers.get(tool_name)
    if handler is not None:
        try:
            value = await handler(tool_call)
        except (WorkflowTerminatedError, WorkflowSupersededError):
            # Workflow control is not a recoverable tool failure.
            raise
        except context.propagate_exceptions:
            raise
        except Exception as exc:
            compact_error = context.error_formatter(exc)
            content = tool_error_message(tool_name, compact_error)
            context.logger.warning(
                "[Bioinformatics] Tool '%s' failed: %s; continuing",
                tool_name,
                compact_error,
            )
            append_tool_message(context, tool_call, content)
            return ToolDispatchResult(DispatchStatus.ERROR, tool_name, content)
        return ToolDispatchResult(DispatchStatus.HANDLED, tool_name, value=value)

    if tool_name in context.known_tool_names:
        return ToolDispatchResult(DispatchStatus.LEGACY_HANDLER, tool_name)

    content = unknown_tool_message(tool_name, context.known_tool_names)
    context.logger.warning(
        "[Bioinformatics] Unknown tool '%s' called (tool_call_id=%s); "
        "responding with error to keep conversation well-formed",
        tool_name,
        tool_call.id,
    )
    append_tool_message(context, tool_call, content)
    return ToolDispatchResult(DispatchStatus.REJECTED, tool_name, content)


def tool_error_message(tool_name: str, compact_error: str) -> str:
    return f"Error processing tool '{tool_name}': {compact_error}"
