"""Round initialization logic."""
import asyncio
import copy
import logging
from dataclasses import replace
from typing import TYPE_CHECKING, Any, Dict, Tuple

from ..constants import PI_DECIDE_SIGNAL
from ..models.schemas import AgentType, AnalysisPhase, BiochemistryIndicator, TaskStatus
from .retry import with_retry

if TYPE_CHECKING:
    from .state import WorkflowState
else:
    WorkflowState = dict

logger = logging.getLogger(__name__)


def _round_stop_terminal_records(
    analysis_state: Any, stop: Any, instance_id: Any,
) -> list:
    """Terminal round-gate answers that could belong to this recommendation.

    ``instance_id=None`` scans every instance for the same round and lineage;
    an explicit id restricts the scan to the presentation being repaired.
    """
    from backend.services.lineage_visibility import record_visible_for_state

    target_round = int(getattr(stop, "round_number", 0) or 0)
    target_lineage = str(getattr(stop, "lineage_id", None) or "main")
    records = []
    for record in getattr(analysis_state, "gate_decision_records", None) or []:
        if str(getattr(record, "gate", "")) != "round_acceptance":
            continue
        if instance_id is not None and str(
            getattr(record, "gate_instance_id", None) or ""
        ) != str(instance_id):
            continue
        if int(getattr(record, "round_number", 0) or 0) != target_round:
            continue
        if str(getattr(record, "lineage_id", None) or "main") != target_lineage:
            continue
        if str(getattr(record, "actor", "")) not in ("user", "co_pi", "timer"):
            continue
        action = getattr(record, "action", None) or {}
        if str(action.get("action") or "") not in ("continue", "stop"):
            continue
        if not record_visible_for_state(record, analysis_state):
            continue
        records.append(record)
    return records


def _batch_review_proves_round_stop(analysis_state: Any, stop: Any) -> bool:
    """Whether one close review directly produced this recommendation."""
    from backend.services.lineage_visibility import record_visible_for_state

    review_id = str(getattr(stop, "review_id", "") or "")
    dispatch_id = str(getattr(stop, "dispatch_id", "") or "")
    if not review_id or not dispatch_id:
        return False
    target_round = int(getattr(stop, "round_number", 0) or 0)
    target_lineage = str(getattr(stop, "lineage_id", None) or "main")
    matching = []
    for review in getattr(analysis_state, "batch_reviews", None) or []:
        # ``BatchReview.id`` is ``review_id:control_action[:suffix]``.  The
        # attempt id is the batch id, never the review identity, so it must
        # not be compared with the recommendation's review id.
        if str(getattr(review, "origin", "") or "") == "proposal_rewrite":
            # Audit-only preservation of a replaced proposal: it is not a
            # close, retry, or closure of this round.
            continue
        actual_review_id = str(getattr(review, "id", "") or "").split(":", 1)[0]
        if actual_review_id != review_id:
            continue
        if str(getattr(review, "dispatch_id", "") or "") != dispatch_id:
            continue
        if int(getattr(review, "round_number", 0) or 0) != target_round:
            continue
        if str(getattr(review, "lineage_id", None) or "main") != target_lineage:
            continue
        if not record_visible_for_state(review, analysis_state):
            continue
        matching.append(review)
    closes = [
        review for review in matching
        if str(getattr(review, "control_action", "") or "") == "close_review"
    ]
    if not closes:
        return False
    continuations = {
        str(getattr(review, "continuation", None) or "") for review in closes
    }
    if continuations - {"", "end_analysis"}:
        # Two close actions with different outcomes cannot both own this one
        # recommendation; leave it to the user instead of picking one.
        return False
    return "end_analysis" in continuations


def _begin_round_stop_recovery(
    analysis_state: Any, stop: Any, old_context: Dict[str, Any],
) -> Dict[str, Any]:
    """Replace an unprovable presentation with one explicit user question."""
    from backend.services.gate_decisions import begin_gate_context

    phase = getattr(analysis_state, "analysis_phase", None)
    stage = str(getattr(phase, "value", None) or phase or "")
    context = begin_gate_context(
        analysis_state,
        "round_acceptance",
        round_number=int(
            getattr(stop, "round_number", 0)
            or getattr(analysis_state, "current_round", 0)
        ),
        stage=stage,
    )
    context["recovery_requires_user"] = True
    context["recovery_of"] = {
        "review_id": str(getattr(stop, "review_id", "") or ""),
        "dispatch_id": str(getattr(stop, "dispatch_id", "") or ""),
        "round_number": int(getattr(stop, "round_number", 0) or 0),
        "lineage_id": str(getattr(stop, "lineage_id", None) or "main"),
        "gate_instance_id": str(old_context.get("instance_id") or ""),
        "decision_ids": dict(old_context.get("decision_ids") or {}),
        "record_ids": list(old_context.get("record_ids") or []),
        # The old presentation stays intact as history; the new instance is
        # the only one that may be answered.
        "context": copy.deepcopy(old_context),
    }
    return context


def _round_stop_round_result(analysis_state: Any, stop: Any):
    target_round = int(getattr(stop, "round_number", 0) or 0)
    target_lineage = str(getattr(stop, "lineage_id", None) or "main")
    review_id = str(getattr(stop, "review_id", "") or "")
    dispatch_id = str(getattr(stop, "dispatch_id", "") or "")
    fallback = None
    for result in reversed(getattr(analysis_state, "round_results", None) or []):
        if int(getattr(result, "round_number", -1) or -1) != target_round:
            continue
        if str(getattr(result, "lineage_id", None) or "main") != target_lineage:
            continue
        if fallback is None:
            fallback = result
        recorded = getattr(result, "pi_stop_recommendation", None)
        if not isinstance(recorded, dict):
            continue
        if (
            str(recorded.get("review_id") or "") == review_id
            and str(recorded.get("dispatch_id") or "") == dispatch_id
        ):
            # Prefer the result that actually created this recommendation;
            # a later result for the same round does not own it.
            return result
    return fallback


def _round_result_proves_round_stop(analysis_state: Any, stop: Any) -> bool:
    """The recommendation must still be the one a round result recorded."""
    target_round = int(getattr(stop, "round_number", 0) or 0)
    target_lineage = str(getattr(stop, "lineage_id", None) or "main")
    review_id = str(getattr(stop, "review_id", "") or "")
    dispatch_id = str(getattr(stop, "dispatch_id", "") or "")
    for result in reversed(getattr(analysis_state, "round_results", None) or []):
        if int(getattr(result, "round_number", -1) or -1) != target_round:
            continue
        if str(getattr(result, "lineage_id", None) or "main") != target_lineage:
            continue
        recorded = getattr(result, "pi_stop_recommendation", None)
        if not isinstance(recorded, dict):
            continue
        if not review_id and not dispatch_id:
            return True
        if (
            str(recorded.get("review_id") or "") == review_id
            and str(recorded.get("dispatch_id") or "") == dispatch_id
        ):
            return True
    return False


def _answer_follows_round_result(record: Any, round_result: Any) -> bool:
    """An answer to this recommendation cannot predate the round result.

    The recommendation itself has no timestamp, but it is created with the
    round result.  A reused gate instance can still hold an answer to an
    earlier recommendation; that answer predates this result and must not be
    applied to the newer one.
    """
    created = getattr(record, "created_at", None)
    completed = (
        getattr(round_result, "timestamp", None)
        if round_result is not None else None
    )
    if created is None or completed is None:
        return False
    try:
        if created.tzinfo is None:
            created = created.astimezone()
        if completed.tzinfo is None:
            completed = completed.astimezone()
        return created >= completed
    except (TypeError, ValueError, OSError):
        return False


def _pending_same_round_stage2(analysis_state: Any):
    """The Stage 1 -> Stage 2 transition that a consumed recommendation owns.

    ``_commit_stage1_same_round_continue`` consumes this recommendation and
    clears the plan in one durable write, then routes the graph.  A restart
    before Stage 2 has produced a plan must reconstruct that route from the
    consumed recommendation; a repaired Stop instead leaves a durable summary
    request, so it cannot be mistaken for this transition.
    """
    from backend.services.lineage_visibility import current_lineage_id

    loop = getattr(analysis_state, "round_loop", None)
    stop = getattr(loop, "round_stop_recommendation", None)
    if (
        stop is None
        or not getattr(stop, "consumed", False)
        or getattr(stop, "resume_stage", None) != "stage2"
        or getattr(loop, "summary_requested", False)
        or int(getattr(stop, "round_number", 0) or 0)
        != int(getattr(analysis_state, "current_round", 0) or 0)
        or str(getattr(stop, "lineage_id", None) or "main")
        != current_lineage_id(analysis_state)
        or getattr(analysis_state, "current_plan", None) is not None
        or not _round_result_proves_round_stop(analysis_state, stop)
    ):
        return None
    return stop


def _stage2_repair_updates(
    state: Any, analysis_state: Any, stop: Any,
) -> Dict[str, Any]:
    """Graph channels for the same-round Stage 1 -> Stage 2 transition."""
    from .agent_nodes.shared import stage2_continuation_updates

    return stage2_continuation_updates(
        _round_stop_round_result(analysis_state, stop),
        state.get("pi_instructions") or {},
    )


class InitializeMixin:
    """Mixin providing round-initialization method. Composed into SingleCellAnalysisWorkflow."""

    async def _run_budget_gate(self, state: WorkflowState) -> WorkflowState:
        from .agent_nodes.run_budget_gate import run_budget_gate_node
        from .gate_recovery import bind_cold_gate_state

        return await run_budget_gate_node(self, bind_cold_gate_state(self, state, "run_budget_gate"))

    async def _mid_batch_park(self, state: WorkflowState) -> WorkflowState:
        from .agent_nodes.mid_batch import mid_batch_park_node
        from .gate_recovery import bind_cold_gate_state

        return await mid_batch_park_node(self, bind_cold_gate_state(self, state, "mid_batch_park"))

    async def _route_archived_round_stop(
        self, state: WorkflowState, analysis_state: Any, stop: Any,
    ) -> Tuple[str, Dict[str, Any]]:
        """Decide how one durable round-stop recommendation is honoured.

        A fresh recommendation goes to the ordinary round gate, which owns the
        decision and applies the normal wait policy.  A recommendation that
        sits behind an already-recorded round answer is repaired only when one
        close review and one terminal decision prove the exit; otherwise the
        old presentation is kept as history and one new user-only recovery
        presentation waits without a timer.
        """
        from backend.services.gate_actions import (
            consume_round_stop_recommendation,
            enter_stage2_after_round_continue,
        )
        from backend.services.gate_decisions import gate_context
        from backend.services.lineage_visibility import current_lineage_id
        from backend.services.state_transaction import StateTransaction

        context = gate_context(analysis_state, "round_acceptance")
        target_round = int(getattr(stop, "round_number", 0) or 0)
        same_round = target_round == int(
            getattr(analysis_state, "current_round", 0) or 0
        )
        same_lineage = str(
            getattr(stop, "lineage_id", None) or "main"
        ) == current_lineage_id(analysis_state)
        if context.get("recovery_requires_user") and same_round:
            # A restart must reuse the same recovery instance and keep waiting.
            return "round_gate", {}
        if not (same_round and same_lineage):
            # This recommendation can never be applied to the current round.
            # It is ignored for this entry (not consumed) so a later fresh
            # recommendation can replace it.
            logger.warning(
                "[%s] Ignoring a round-stop recommendation for another "
                "round/lineage (round=%s lineage=%s)",
                self.session_id, target_round,
                getattr(stop, "lineage_id", None),
            )
            return "ignored", {}

        instance_id = str(context.get("instance_id") or "")
        instance_records = (
            _round_stop_terminal_records(analysis_state, stop, instance_id)
            if instance_id else []
        )
        context_answered = bool(
            instance_id
            and int(context.get("round_number", -1) or -1) == target_round
            and (
                context.get("terminal_recorded")
                or context.get("presentation_resolved")
            )
        )
        previously_answered = bool(
            context_answered
            or _round_stop_terminal_records(analysis_state, stop, None)
        )
        if not previously_answered:
            # Fresh end_analysis: the ordinary round gate must still decide
            # with its normal policy.  Migration never turns it into a wait.
            return "round_gate", {}

        record = None
        all_records = _round_stop_terminal_records(
            analysis_state, stop, None,
        )
        if len(instance_records) == 1 and len(all_records) == 1:
            candidate = instance_records[0]
            terminal_id = str(
                (context.get("decision_ids") or {}).get("terminal") or ""
            )
            bound_ids = {
                str(item) for item in (context.get("record_ids") or [])
            }
            if terminal_id:
                bound_ids.add(terminal_id)
            if (
                candidate.id in bound_ids
                and (not terminal_id or terminal_id == candidate.id)
                and _round_result_proves_round_stop(analysis_state, stop)
                and _answer_follows_round_result(
                    candidate, _round_stop_round_result(analysis_state, stop),
                )
                and _batch_review_proves_round_stop(analysis_state, stop)
            ):
                record = candidate
        if record is None:
            transaction = StateTransaction(analysis_state)
            try:
                _begin_round_stop_recovery(analysis_state, stop, context)
                await self._send_state_sync(
                    analysis_state, "round_stop_recovery_required",
                    raise_on_save_error=True,
                )
            except BaseException as exc:
                transaction.rollback(exc)
                raise
            logger.warning(
                "[%s] Round-stop recommendation for round %s is not uniquely "
                "provable; returning to a user-only recovery gate",
                self.session_id, target_round,
            )
            return "round_gate", {}

        kind = str((record.action or {}).get("action") or "")
        if kind == "stop":
            from backend.models.schema_parts.round_loop import ReviewContinuation

            transaction = StateTransaction(analysis_state)
            try:
                if not consume_round_stop_recommendation(
                    analysis_state, "stop",
                ):
                    transaction.rollback()
                    return "ignored", {}
                # Reconstruct only the durable summary destination for the
                # archived actor.  This answer was already recorded when the
                # round stopped; replaying it must not run the live Stop sweep,
                # which cancels sibling dispatches/parks and rewrites the
                # archived review origin.  One forced write carries the whole
                # destination so a restart after it routes to the report.
                loop = analysis_state.round_loop
                actor = str(getattr(record, "actor", "") or "co_pi")
                if actor not in {"user", "co_pi", "timer"}:
                    actor = "co_pi"
                if actor == "user":
                    loop.user_summary_requested = True
                loop.summary_request_origin = actor
                loop.phase = "stopped"
                analysis_state.final_report_requested = True
                if loop.execution_review_continuation is None:
                    # An archived review continuation is history and is never
                    # rewritten; only a missing cursor is reconstructed for
                    # older records that have no durable summary route.
                    loop.execution_review_continuation = ReviewContinuation(
                        action="end_analysis",
                        origin=actor,
                        reason="Recovered archived Stop & Summarize decision.",
                        review_available=False,
                    )
                if getattr(analysis_state, "original_max_rounds", None) is None:
                    analysis_state.original_max_rounds = analysis_state.max_rounds
                analysis_state.max_rounds = analysis_state.current_round
                await self._send_state_sync(
                    analysis_state, "round_stop_recovered",
                    raise_on_save_error=True,
                )
            except BaseException as exc:
                transaction.rollback(exc)
                raise
            return "stop", {}

        if getattr(stop, "resume_stage", None) == "stage2":
            transaction = StateTransaction(analysis_state)
            try:
                # This repair path is the same-round transition owner: it
                # commits the transition, so it may consume the recommendation.
                if not enter_stage2_after_round_continue(analysis_state):
                    transaction.rollback()
                    return "ignored", {}
                self._set_status(analysis_state, TaskStatus.RUNNING)
                updates = _stage2_repair_updates(state, analysis_state, stop)
                await self._send_state_sync(
                    analysis_state, "round_stop_recovered_stage2",
                    raise_on_save_error=True,
                )
            except BaseException as exc:
                transaction.rollback(exc)
                raise
            return "stage2", updates

        transaction = StateTransaction(analysis_state)
        try:
            if not consume_round_stop_recommendation(
                analysis_state, "continue",
            ):
                transaction.rollback()
                return "ignored", {}
            await self._send_state_sync(
                analysis_state, "round_stop_recovered",
                raise_on_save_error=True,
            )
        except BaseException as exc:
            transaction.rollback(exc)
            raise
        return "continue", {}

    @with_retry("initialize_round")
    async def _initialize_round(self, state: WorkflowState) -> WorkflowState:
        """Initialize a new analysis round, processing any pending user input"""
        analysis_state = state["analysis_state"]
        from .loop_state import loop_entry_target, resolve_loop_entry
        from ..services.loop_recovery import hydrate_continuation_channels

        hydrate_continuation_channels(analysis_state, state)
        from .agent_nodes.mid_batch import pending_mid_batch_park

        pending_park = pending_mid_batch_park(analysis_state)
        if pending_park is not None:
            if pending_park.status in {"pending", "answering", "answered"}:
                self._current_analysis_state = analysis_state
                self._current_graph_state = state
                return {
                    **state,
                    "analysis_state": analysis_state,
                    "_preserve_round_on_initialize": False,
                    "_resume_loop_target": "mid_batch_park",
                    "_resume_round_gate": False,
                    "current_round": analysis_state.current_round,
                    "should_continue": True,
                    "human_stop_requested": False,
                }
            analysis_state.round_loop.pending_mid_batch_park_id = None
        loop_entry = resolve_loop_entry(analysis_state, state)
        if loop_entry.round_stop_recommendation is not None:
            route, updates = await self._route_archived_round_stop(
                state, analysis_state, loop_entry.round_stop_recommendation,
            )
            if route == "round_gate":
                logger.info(
                    "[%s] Restart at the durable round-stop recommendation; "
                    "preserving round %s and routing to the round gate",
                    self.session_id,
                    analysis_state.current_round,
                )
                return {
                    **state,
                    "analysis_state": analysis_state,
                    "_preserve_round_on_initialize": False,
                    "_resume_loop_target": None,
                    "_resume_round_gate": True,
                    "current_round": analysis_state.current_round,
                    "should_continue": True,
                    "human_stop_requested": False,
                }
            if route in ("stop", "stage2"):
                return {
                    **state,
                    "analysis_state": analysis_state,
                    "_preserve_round_on_initialize": False,
                    "_resume_loop_target": (
                        "planning_dialogue" if route == "stage2" else None
                    ),
                    "_resume_round_gate": False,
                    "current_round": analysis_state.current_round,
                    "should_continue": route != "stop",
                    "human_stop_requested": route == "stop",
                    **updates,
                }
            if route == "continue":
                # The recommendation and its continuation were consumed in
                # this write; re-resolve every remaining durable entry fact.
                loop_entry = resolve_loop_entry(analysis_state, state)
            else:
                # It cannot apply here (another round/lineage); ignore it for
                # this entry without consuming historical state.
                loop_entry = replace(
                    loop_entry, round_stop_recommendation=None,
                )
        loop_target = loop_entry_target(loop_entry)
        if loop_target is not None:
            # A durable loop owner survives restarts: keep the round, plan,
            # charges and cache, then route to the exact real owner instead of
            # incrementing the round or starting a fresh planning dialogue.
            summary_stop = loop_target == "generate_final_report"
            logger.info(
                "[%s] Resuming durable loop phase=%s target=%s (round=%s)",
                self.session_id,
                loop_entry.phase,
                loop_target,
                analysis_state.current_round,
            )
            return {
                **state,
                "analysis_state": analysis_state,
                "_preserve_round_on_initialize": False,
                "_resume_loop_target": loop_target,
                "_resume_round_gate": False,
                "current_round": analysis_state.current_round,
                "should_continue": not summary_stop,
                "human_stop_requested": summary_stop,
            }
        from ..services.run_budget_gate import run_budget_row

        pending_run_budget = run_budget_row(analysis_state)
        if pending_run_budget is not None:
            self._current_analysis_state = analysis_state
            self._current_graph_state = state
            if pending_run_budget.status in {"open", "queued"}:
                self._set_status(analysis_state, TaskStatus.WAITING_INPUT)
                await self._send_state_sync(
                    analysis_state, "run_budget_gate",
                    raise_on_save_error=True,
                )
            return {
                **state,
                "analysis_state": analysis_state,
                "_preserve_round_on_initialize": False,
                "_resume_loop_target": "run_budget_gate",
                "_resume_round_gate": False,
                "current_round": analysis_state.current_round,
                "should_continue": True,
                "human_stop_requested": False,
            }

        pending_stage2 = _pending_same_round_stage2(analysis_state)
        if pending_stage2 is not None:
            # The same-round Stage 2 continuation was committed before the
            # process restarted; resume its exact owner without a new round.
            self._set_status(analysis_state, TaskStatus.RUNNING)
            updates = _stage2_repair_updates(
                state, analysis_state, pending_stage2,
            )
            logger.info(
                "[%s] Re-entering the committed Stage 2 continuation for "
                "round %s",
                self.session_id, analysis_state.current_round,
            )
            return {
                **state,
                "analysis_state": analysis_state,
                "_preserve_round_on_initialize": False,
                "_resume_loop_target": "planning_dialogue",
                "_resume_round_gate": False,
                "current_round": analysis_state.current_round,
                "should_continue": True,
                "human_stop_requested": False,
                **updates,
            }

        # Only an explicit Start on an idle/manual restore preserves the round
        # captured by the snapshot. Durable restore origin (`last_restored_*`)
        # is lineage, never round arithmetic: a semantic direction action that
        # routes through check_convergence must initialize the next round.
        preserve_restore = bool(state.get("_preserve_round_on_initialize", False))

        if not preserve_restore:
            from ..services.lineage_visibility import current_lineage_id
            from ..services.run_budget import check_run_budget
            from ..services.execution_cycles import budget_scope
            from ..services.run_budget_gate import build_run_budget_row

            lineage = current_lineage_id(analysis_state)
            target_round = int(analysis_state.current_round or 0) + 1
            wall_issues = check_run_budget(
                analysis_state,
                mandate=analysis_state.research_mandate,
                admission_identity=(lineage, target_round),
                new_direction=False,
            )
            if wall_issues:
                from ..services.escalations import enqueue_escalation

                row = build_run_budget_row(
                    analysis_state,
                    issues=wall_issues,
                    admission_identity=(lineage, target_round),
                    resume_target="initialize_round",
                    plan_id=str(
                        getattr(analysis_state.current_plan, "id", "") or ""
                    ),
                    queue=[
                        dict(item)
                        for item in (analysis_state.directions_queue or [])
                    ],
                    current_direction=str(
                        analysis_state.current_round_direction or ""
                    ),
                    budget_scope=budget_scope(
                        analysis_state,
                        str(
                            getattr(analysis_state.current_plan, "stage", "")
                            or "full"
                        ),
                        round_number=target_round,
                    ),
                    stage=str(
                        getattr(analysis_state.current_plan, "stage", "") or "full"
                    ),
                )
                enqueue_escalation(analysis_state, row)
                self._set_status(analysis_state, TaskStatus.WAITING_INPUT)
                await self._send_state_sync(
                    analysis_state, "run_budget_gate",
                    raise_on_save_error=True,
                )
                return {
                    **state,
                    "analysis_state": analysis_state,
                    "_preserve_round_on_initialize": False,
                    "_resume_loop_target": "run_budget_gate",
                    "_resume_round_gate": False,
                    "current_round": analysis_state.current_round,
                    "should_continue": True,
                    "human_stop_requested": False,
                }

        admission_kwargs = None
        direction_start_transaction = None
        prospective_direction = (
            not preserve_restore
            and analysis_state.analysis_phase == AnalysisPhase.INNOVATION
        )
        if prospective_direction:
            from ..services.lineage_visibility import current_lineage_id
            from ..services.run_budget import (
                check_run_budget,
                direction_identity_admitted,
                heartbeat,
                record_direction_admission,
                start_active_clock,
                budget_policy_digest,
            )
            from ..services.execution_cycles import budget_scope
            from ..services.run_budget_gate import build_run_budget_row

            lineage = current_lineage_id(analysis_state)
            target_round = int(analysis_state.current_round or 0) + 1
            admitted = direction_identity_admitted(
                analysis_state, lineage, target_round,
            )
            start_active_clock(analysis_state)
            heartbeat(analysis_state)
            issues = check_run_budget(
                analysis_state,
                mandate=analysis_state.research_mandate,
                admission_identity=(lineage, target_round),
                new_direction=not admitted,
            )
            if issues:
                from ..services.escalations import enqueue_escalation

                queue_snapshot = [
                    dict(item)
                    for item in (analysis_state.directions_queue or [])
                ]
                row = build_run_budget_row(
                    analysis_state,
                    issues=issues,
                    admission_identity=(lineage, target_round),
                    resume_target="initialize_round",
                    plan_id=str(
                        getattr(analysis_state.current_plan, "id", "") or ""
                    ),
                    intent_dispatch_id=str(
                        getattr(
                            analysis_state.round_loop.pending_text_revision_dispatch,
                            "dispatch_id", "",
                        ) or ""
                    ),
                    queue=queue_snapshot,
                    current_direction=str(
                        analysis_state.current_round_direction or ""
                    ),
                    budget_scope=budget_scope(
                        analysis_state,
                        str(
                            getattr(analysis_state.current_plan, "stage", "")
                            or "full"
                        ),
                        round_number=target_round,
                    ),
                    stage=str(
                        getattr(analysis_state.current_plan, "stage", "") or ""
                    ),
                )
                row = enqueue_escalation(analysis_state, row)
                self._set_status(analysis_state, TaskStatus.WAITING_INPUT)
                await self._send_state_sync(
                    analysis_state, "run_budget_gate",
                    raise_on_save_error=True,
                )
                return {
                    **state,
                    "analysis_state": analysis_state,
                    "_preserve_round_on_initialize": False,
                    "_resume_loop_target": "run_budget_gate",
                    "_resume_round_gate": False,
                    "current_round": analysis_state.current_round,
                    "should_continue": True,
                    "human_stop_requested": False,
                }
            admission_kwargs = dict(
                origin_lineage_id=lineage,
                round_number=target_round,
                budget_policy_digest=budget_policy_digest(
                    analysis_state.research_mandate
                ),
                direction_label=(
                    str(
                        (analysis_state.directions_queue or [{}])[0].get(
                            "direction", ""
                        )
                    )
                    if analysis_state.directions_queue
                    else str(analysis_state.user_chosen_direction or "")
                )[:1000],
                plan_id=str(
                    getattr(analysis_state.current_plan, "id", "") or ""
                ),
            )
        if prospective_direction:
            from backend.services.state_transaction import StateTransaction

            direction_start_transaction = StateTransaction(analysis_state)
        # P1-1: commit the previously peeked direction. If current_round_direction
        # matches the head of the queue, the prior round completed successfully
        # (otherwise LangGraph would have replayed from checkpoint without
        # current_round_direction set) → consume it now.
        if (
            not preserve_restore
            and
            analysis_state.current_round_direction
            and analysis_state.directions_queue
            and analysis_state.directions_queue[0].get("direction") == analysis_state.current_round_direction
        ):
            consumed = analysis_state.directions_queue.pop(0)
            logger.info(
                f"[{self.session_id}] Direction consumed at round entry: "
                f"{consumed.get('direction', '')[:80]} (remaining queue: {len(analysis_state.directions_queue)})"
            )
        if not preserve_restore:
            analysis_state.current_round_direction = ""

        # P3-5: business default — if resuming in INNOVATION after round 1 with
        # no direction chosen and no pending input, default to PI_DECIDE so the
        # workflow doesn't run directionless. This belongs in workflow (not the
        # resume route) because it's a workflow-state invariant, not a transport
        # concern. The route just signals "resume"; defaults live here.
        if (
            analysis_state.analysis_phase == AnalysisPhase.INNOVATION
            and analysis_state.current_round >= 1
            and not analysis_state.user_chosen_direction
            and not analysis_state.directions_queue
            and not analysis_state.pending_human_input
            and not analysis_state.user_chosen_directions
        ):
            analysis_state.user_chosen_direction = PI_DECIDE_SIGNAL
            analysis_state.pending_human_input = PI_DECIDE_SIGNAL
            logger.info(f"[{self.session_id}] Round init without direction: defaulting to PI_DECIDE")
            effective_max = analysis_state.max_rounds if analysis_state.max_rounds > 0 else 2
            if analysis_state.current_round >= effective_max:
                analysis_state.max_rounds = analysis_state.current_round + 1
                logger.info(
                    f"[{self.session_id}] Extended max_rounds to {analysis_state.max_rounds} for PI_DECIDE default"
                )

        # Update current analysis state for callbacks (e.g., literature_callback)
        self._current_analysis_state = analysis_state
        self._current_graph_state = state
        logger.info(f"[{self.session_id}] Initializing round {analysis_state.current_round + 1}")
        
        # Process pending human input (if any)
        human_guidance = None
        user_action = None
        new_data_files = []
        adjusted_instructions = None
        
        if analysis_state.pending_human_input or analysis_state.pending_uploaded_files:
            human_message = analysis_state.pending_human_input or ""
            uploaded_files = analysis_state.pending_uploaded_files or []
            
            await self._send_message(
                "human_input_received",
                f"Processing user input: {human_message[:100]}{'...' if len(human_message) > 100 else ''}" + 
                (f" ({len(uploaded_files)} files)" if uploaded_files else ""),
                AgentType.PI
            )
            
            # Let PI Agent process the user input
            pi_response = await self.pi_agent.process_user_input(
                analysis_state,
                human_message,
                uploaded_files
            )
            
            user_action = pi_response.get("action", "continue")
            human_guidance = human_message
            
            await self._send_message(
                "response",
                pi_response.get("response", "Acknowledged"),
                AgentType.PI
            )
            
            # Check if user requested to stop
            if user_action == "stop":
                await self._send_message(
                    "status",
                    "User requested to conclude analysis. Generating final report...",
                    AgentType.PI
                )
                # Clear pending input
                analysis_state.pending_human_input = None
                analysis_state.pending_uploaded_files = []
                
                return {
                    **state,
                    "analysis_state": analysis_state,
                    "_preserve_round_on_initialize": False,
                    "should_continue": False,
                    "human_stop_requested": True
                }
            
            # Process file assignments from PI
            file_assignments = pi_response.get("file_assignments", {})

            # Track new data files for prioritized analysis
            if file_assignments.get("pathology"):
                for file_info in file_assignments["pathology"]:
                    if file_info:
                        new_data_files.append({
                            "section": "pathology",
                            "filename": file_info.get("filename"),
                            "data_type": file_info.get("image_type", "user_upload"),
                            "reason": file_info.get("reason", "")
                        })

            # Extract and add biochemistry values from user input
            biochemistry_values = pi_response.get("biochemistry_values", {})
            if biochemistry_values and isinstance(biochemistry_values, dict):
                for indicator, data in biochemistry_values.items():
                    if isinstance(data, dict) and "value" in data:
                        try:
                            value = float(data["value"])
                            result = BiochemistryIndicator(
                                indicator=indicator,
                                value=value,
                                unit=data.get("unit", ""),
                                origin="extracted",
                                interpretation=data.get("interpretation")
                            )
                            analysis_state.biochemistry_indicators.append(result)
                            logger.info(f"[{self.session_id}] Added biochemistry value: {indicator}={value} {data.get('unit', '')}")
                        except (ValueError, TypeError) as e:
                            logger.warning(f"[{self.session_id}] Failed to parse biochemistry value for {indicator}: {e}")

            # Track biochemistry data in new_data_files for agent activation logic
            if biochemistry_values:
                new_data_files.append({
                    "section": "biochemistry",
                    "filename": None,
                    "data_type": "indicator_values",
                    "reason": "User-provided biochemistry indicators"
                })

            # Track biochemistry files from file_assignments (reuse from line 1793)
            if file_assignments.get("biochemistry"):
                for file_info in file_assignments["biochemistry"]:
                    if file_info:
                        new_data_files.append({
                            "section": "biochemistry",
                            "filename": file_info.get("filename"),
                            "data_type": file_info.get("image_type", "user_upload"),
                            "reason": file_info.get("reason", "")
                        })

            # Get adjusted instructions
            adjusted_instructions = pi_response.get("adjusted_instructions")
            
            # Clear pending input
            analysis_state.pending_human_input = None
            analysis_state.pending_uploaded_files = []
        
        # Increment the round and reset the previous plan/cache boundary
        # unless this is an explicit Start on an idle/manual restore, whose
        # one-shot flag keeps the captured round in place.
        if not preserve_restore:
            if admission_kwargs is not None:
                record_direction_admission(analysis_state, **admission_kwargs)
            analysis_state.current_round += 1
            # Clear the previous round's approved plan so the new round
            # actually runs planning_dialogue. Without this, _pi_planning's
            # "already approved" early-return short-circuits the next round.
            # Both are cleared together: the next round must plan anew and
            # must not replay a cached result from the round just completed.
            analysis_state.current_plan = None
            analysis_state.current_round_cache = None

        self._set_status(analysis_state, TaskStatus.RUNNING)

        # Clear residual should_continue from previous convergence check
        # to prevent stale False value from terminating an extended round
        state["should_continue"] = True

        try:
            # The admission and initialized round/consumed input share one
            # durable commit. An earlier input-processing failure cannot
            # leave a charged direction round that never actually started.
            if direction_start_transaction is not None:
                await self._send_state_sync(
                    analysis_state, "round_start", raise_on_save_error=True,
                )
            else:
                await self._send_state_sync(analysis_state, "round_start")
        except BaseException as exc:
            if direction_start_transaction is not None:
                direction_start_transaction.rollback(exc)
            raise
        await self._send_message(
            "status",
            f"Starting round {analysis_state.current_round} analysis"
        )

        result = {
            **state,
            "analysis_state": analysis_state,
            # Read-and-consume in the returned channel itself. Popping the
            # local state dict is not a graph channel update: LangGraph merges
            # the node's return, so the explicit False is what consumes the
            # one-shot flag for every later node and invocation.
            "_preserve_round_on_initialize": False,
            # Explicitly consume routing channels retained by LangGraph merges;
            # a budget grant's initialize_round target must not route back here.
            "_resume_loop_target": None,
            "_resume_round_gate": False,
            "current_round": analysis_state.current_round,
            "human_guidance": human_guidance,
            "user_action": user_action,
            "new_data_files": new_data_files,
            "adjusted_instructions": adjusted_instructions,
            "pathology_result": None,
            "bioinformatics_result": None,
            "biochemistry_result": None,
            "literature_result": None,
            "round_result": None,
            # Clear retry-related state for new round
            "node_retry_count": {},
            "node_errors": {},
            "failed_node": None,
            # Reset skip_nodes so stale values from previous round do not carry over
            "skip_nodes": [],
            # Reset planning_context so stale stage1 data from previous round doesn't leak
            "planning_context": None,
            # Reset plan approval so the new round runs planning_dialogue;
            # paired with clearing analysis_state.current_plan above.
            # An explicit Start restores an already-approved plan; every
            # semantic continuation clears it so the new round plans afresh.
            "plan_approved": (
                bool(
                    analysis_state.current_plan
                    and analysis_state.current_plan.status == "approved"
                )
                if preserve_restore
                else False
            ),
            "plan_revision_needed": False,
            "plan_revision_resume": False,
            # Reset continuation flags for new round
            "should_continue": True,
            "human_stop_requested": False,
            "human_guidance_processed": False,
        }

        # Carry forward the graph-node resume target from the initial workflow
        # state so the routing decision survives the initialize_round node.
        #
        # Note: `_restore_resume_node` is not a declared `WorkflowState` channel,
        # so LangGraph drops it from both the invoke input and every node write.
        # There is no node→branch passthrough to rescue it either: a router whose
        # state parameter is type-annotated -- `_should_continue_after_init` is --
        # receives the declared channels rather than the node's raw return. This
        # re-emit and the branch it feeds are therefore inert; they are kept
        # because making them live would require declaring the channel, and a
        # declared one-shot target must then also be consumed here or every
        # later round would re-route to it.
        #
        # The graph-node jump does not depend on any of that. It is performed by
        # `_route_from_restore_entry` off `_restore_entry_plan`, which *is*
        # declared, for exactly the reason above.
        restore_node = state.get("_restore_resume_node")
        if restore_node is not None:
            result["_restore_resume_node"] = restore_node

        return result
