"""Graph owner for the pre-admission run-budget question."""
from __future__ import annotations

import asyncio
from typing import Any, Dict

from backend.services.restart_intent import settle_host_answer
from backend.models.schemas import TaskStatus
from backend.services.escalations import record_resolution
from backend.services.state_transaction import StateTransaction
from backend.services.run_budget_gate import (
    accepted_limitations,
    apply_run_budget_grant,
    run_budget_policy_matches,
    run_budget_row,
)


async def run_budget_gate_node(self: Any, state: Dict[str, Any]) -> Dict[str, Any]:
    analysis_state = state["analysis_state"]
    captured_row = run_budget_row(analysis_state)
    row = captured_row

    async def _publish_ready_question(
        transaction: Any = None,
    ) -> None:
        """Durably save, acknowledge and expose one open host question."""
        from backend.services.escalations import acknowledge_host_questions
        from .text_plan_batch import persist_review_state

        if transaction is None:
            transaction = StateTransaction(analysis_state)
        try:
            self._set_status(analysis_state, TaskStatus.WAITING_INPUT)
            if not await persist_review_state(self, analysis_state):
                raise RuntimeError("The run-budget question could not be saved; no new work was started.")
        except BaseException as exc:
            transaction.rollback(exc)
            raise
        acknowledge_host_questions(analysis_state)
        send_sync = getattr(self, "_send_state_sync", None)
        if callable(send_sync):
            await send_sync(
                analysis_state, "gate_protocol_ready", persist=False,
            )

    async def _wait() -> None:
        from backend.services.run_budget import (
            park as budget_park, resume as budget_resume,
        )

        published = False
        if row is not None and row.status in {"queued", "open"}:
            budget_park(analysis_state, "escalation", str(row.id))
            budget_park(
                analysis_state, "native_gate",
                f"run_budget:{row.gate_instance_id}",
            )
        try:
            while row is not None:
                from backend.state import sessions

                owner = sessions.get(str(analysis_state.id))
                if owner is not None and owner is not analysis_state:
                    raise RuntimeError(
                        "The run-budget gate owner changed while parked; the "
                        "stale row was not mutated."
                    )
                if analysis_state.round_loop.user_summary_requested:
                    return
                pause_event = getattr(self, "_pause_event", None)
                if analysis_state.status == TaskStatus.PAUSED or (
                    pause_event is not None and not pause_event.is_set()
                ):
                    await asyncio.sleep(0.05)
                    continue
                from backend.services.unattended_policy import reopen_unverified_receipt
                if await reopen_unverified_receipt(self, analysis_state, row):
                    published = False
                    continue
                if row.status not in {"queued", "open"}:
                    return
                if row.status == "queued":
                    from backend.services.escalations import (
                        next_promotable_escalation,
                        promote_next_queued_escalation,
                    )

                    # Only a real promotion may snapshot the session; an idle
                    # ownerless queue is a pure read plus a fallback wait.
                    if next_promotable_escalation(analysis_state) is None:
                        event = getattr(self, "_batch_review_event", None)
                        if event is not None:
                            try:
                                await asyncio.wait_for(
                                    event.wait(), timeout=0.5,
                                )
                            except asyncio.TimeoutError:
                                pass
                            else:
                                event.clear()
                        else:
                            await asyncio.sleep(0.5)
                        continue
                    # The promotion is part of the durable transition: either
                    # the promoted row and its ready projection are saved, or
                    # the open row is rolled back to its queued state.
                    transaction = StateTransaction(analysis_state)
                    promoted = promote_next_queued_escalation(analysis_state)
                    if promoted is None:
                        transaction.rollback()
                        await asyncio.sleep(0.5)
                        continue
                    if promoted is row:
                        # The promoted host question's ready projection belongs
                        # to the same forced save that opened it.
                        from .text_plan_batch import prepare_promoted_question

                        prepare_promoted_question(
                            analysis_state, promoted, transaction,
                        )
                        await _publish_ready_question(transaction)
                        published = True
                        continue
                    # The shared queue promoted another owner's row; save
                    # and publish it instead of leaving an unsaved open
                    # question behind.
                    from .text_plan_batch import publish_promoted_question

                    await publish_promoted_question(
                        self, analysis_state, promoted, transaction,
                    )
                    continue
                if not published:
                    await _publish_ready_question()
                    published = True
                    continue
                from backend.services.unattended_policy import expire_host_question
                if await expire_host_question(self, analysis_state, row):
                    return
                event = getattr(self, "_batch_review_event", None)
                if event is None:
                    return
                try:
                    await asyncio.wait_for(event.wait(), timeout=1.0)
                except asyncio.TimeoutError:
                    continue
                event.clear()
                answer = getattr(self, "_batch_review_answer", None)
                if (
                    isinstance(answer, dict)
                    and str(answer.get("escalation_id") or "") == str(row.id)
                ):
                    self._batch_review_answer = None
        finally:
            if row is not None:
                budget_resume(analysis_state, "escalation", str(row.id))
                budget_resume(
                    analysis_state, "native_gate",
                    f"run_budget:{row.gate_instance_id}",
                )

    await _wait()
    from backend.state import sessions

    current_owner = sessions.get(str(analysis_state.id))
    if current_owner is not None and current_owner is not analysis_state:
        raise RuntimeError(
            "The run-budget gate owner changed while parked; the stale row "
            "was not applied or saved."
        )
    row = run_budget_row(analysis_state) or captured_row
    # Stop is authoritative even after the row was withdrawn/removed from the
    # open-question projection. Never route to initialize_round first.
    if bool(
        getattr(analysis_state.round_loop, "user_summary_requested", False)
    ):
        stop_tx = StateTransaction(analysis_state)
        try:
            if row is not None and row.resolution_phase != "consumed":
                record_resolution(row, "consumed", row.result_summary or {})
                settle_host_answer(analysis_state, row)
            self._set_status(analysis_state, TaskStatus.RUNNING)
            await self._send_state_sync(
                analysis_state, "run_budget_gate_stopped",
                raise_on_save_error=True,
            )
        except BaseException as exc:
            stop_tx.rollback(exc)
            raise
        return {
            **state,
            "analysis_state": analysis_state,
            "_resume_loop_target": "generate_final_report",
            "should_continue": True,
        }
    if row is None:
        return {
            **state,
            "analysis_state": analysis_state,
            "_resume_loop_target": "initialize_round",
            "should_continue": True,
        }
    if row.status == "withdrawn":
        withdrawn_tx = StateTransaction(analysis_state)
        try:
            record_resolution(row, "consumed", row.result_summary or {})
            settle_host_answer(analysis_state, row)
            self._set_status(analysis_state, TaskStatus.RUNNING)
            await self._send_state_sync(
                analysis_state, "run_budget_gate_withdrawn",
                raise_on_save_error=True,
            )
        except BaseException as exc:
            withdrawn_tx.rollback(exc)
            raise
        return {
            **state,
            "analysis_state": analysis_state,
            "_resume_loop_target": "generate_final_report",
            "should_continue": True,
        }
    if row.status not in {"answered", "timed_out"} or not row.answer:
        raise RuntimeError(
            "The run-budget gate has no durable answer; no new work was started."
        )
    summary = dict(row.result_summary or {})
    if str(summary.get("subcontext") or "") != "run_budget":
        raise RuntimeError("The run-budget row lost its exact subcontext")
    target = str(summary.get("resume_target") or "")
    if target not in {
        "initialize_round", "bioinformatics_analysis", "integration_synthesis",
    }:
        raise RuntimeError(
            "The run-budget row has no supported resume target; no new work "
            "was started."
        )
    from backend.services.lineage_visibility import current_lineage_id

    identity = dict(summary.get("admission_identity") or {})
    if (
        str(identity.get("origin_lineage_id") or "main")
        != current_lineage_id(analysis_state)
    ):
        raise RuntimeError(
            "The run-budget question belongs to a replaced lineage; no grant "
            "or new work was applied."
        )
    if not run_budget_policy_matches(row, analysis_state.research_mandate):
        raise RuntimeError(
            "The run-budget policy changed while the question was parked; the "
            "stale answer was not applied."
        )
    plan = getattr(analysis_state, "current_plan", None)
    if (
        str(summary.get("plan_id") or "")
        and str(summary.get("plan_id") or "") != str(getattr(plan, "id", "") or "")
    ):
        raise RuntimeError("The run-budget question's plan changed")
    if str(summary.get("budget_scope") or ""):
        expected_scope = (
            f"r{int(identity.get('round_number') or 0)}:"
            f"{str(summary.get('stage') or getattr(plan, 'stage', '') or 'stage1')}"
        )
        if str(summary.get("budget_scope") or "") != expected_scope:
            raise RuntimeError("The run-budget question's budget scope changed")
    if (
        str(summary.get("intent_dispatch_id") or "")
        and getattr(
            getattr(analysis_state.round_loop, "pending_text_revision_dispatch", None),
            "dispatch_id", "",
        ) not in {"", str(summary.get("intent_dispatch_id") or "")}
    ):
        raise RuntimeError("The run-budget question's dispatch intent changed")
    if (
        target == "initialize_round"
        and list(summary.get("queue") or [])
        != [dict(item) for item in (analysis_state.directions_queue or [])]
    ):
        raise RuntimeError(
            "The run-budget question's queue changed while parked; no stale "
            "round was started."
        )
    if (
        str(summary.get("current_direction") or "")
        and str(summary.get("current_direction") or "")
        != str(analysis_state.current_round_direction or "")
    ):
        raise RuntimeError("The run-budget question's current direction changed")
    actor = row.answered_by or "user"
    policy_code = ""
    if actor == "timer":
        from backend.services.unattended_policy import receipt_matches
        if not receipt_matches(analysis_state, row):
            raise RuntimeError("The saved budget timer is no longer bound to this question")
        policy_code = row.result_summary["policy_code"]
    action = dict(row.answer)
    transaction = StateTransaction(analysis_state)
    try:
        action_name = str(action.get("action") or "")
        if action_name == "extend_run_budget":
            apply_run_budget_grant(analysis_state, row, action)
        elif action_name == "accept_run_budget_limitations":
            accepted_limitations(analysis_state, row, actor=actor, policy_code=policy_code)
        if action_name in {
            "accept_run_budget_limitations", "stop_run_budget",
        }:
            # The user's terminal choice must also cancel the refused durable
            # continuation. Otherwise a restart would re-dispatch or re-ask
            # the work the user chose not to run. This uses the same user
            # summary stop that ordinary Stop and mid-batch Stop record.
            from backend.services.execution_cycles import (
                record_user_summary_request,
            )

            record_user_summary_request(
                analysis_state, actor=actor, policy_code=policy_code,
                reason=(
                    ("The unattended policy" if actor == "timer" else "User") +
                    " accepted the run-budget limitations before dispatch; "
                    "the pending dispatch intent and review were cancelled."
                    if action_name == "accept_run_budget_limitations"
                    else "User stopped at the run-budget gate before dispatch; "
                    "the pending dispatch intent and review were cancelled."
                ),
            )
            target = "generate_final_report"
        record_resolution(
            row, "consumed",
            {
                **summary,
                "action": action,
                "applied": True,
            },
        )
        settle_host_answer(analysis_state, row)
        self._set_status(analysis_state, TaskStatus.RUNNING)
        await self._send_state_sync(
            analysis_state, "run_budget_gate_consumed", raise_on_save_error=True,
        )
    except BaseException as exc:
        transaction.rollback(exc)
        raise
    return {
        **state,
        "analysis_state": analysis_state,
        "_resume_loop_target": target,
        "should_continue": True,
    }
