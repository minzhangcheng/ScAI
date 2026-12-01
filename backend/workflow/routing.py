"""Pure routing functions for the workflow graph. Stateless except for logging."""
import logging

from ..models.schemas import AnalysisPhase, TaskStatus
from .state import WorkflowState

logger = logging.getLogger(__name__)


class RoutingMixin:
    """Mixin providing graph-routing decision functions. Composed into SingleCellAnalysisWorkflow."""

    session_id: str  # provided by concrete class
    config: object   # provided by concrete class

    def _should_plan(self, state: "WorkflowState") -> str:
        """Determine if planning dialogue is needed."""
        analysis_state = state["analysis_state"]
        plan = analysis_state.current_plan
        # If plan is already approved (from revision), skip to execution
        if plan and plan.status == "approved":
            return "skip_planning"
        return "do_planning"

    def _after_planning_dialogue(self, state: "WorkflowState") -> str:
        """Do not turn a planning failure into a successful final report."""
        if state.get("plan_scope_save_failed"):
            logger.error(
                f"[{self.session_id}] Planning scope decision was not persisted; "
                "ending without a model retry"
            )
            return "failed"
        if state.get("plan_scope_waiting_for_input"):
            logger.info(
                f"[{self.session_id}] Planning is waiting for real Round 1 "
                "evidence; parking at the input boundary"
            )
            return "wait_input"
        if state.get("failed_node") == "planning_dialogue":
            logger.error(
                f"[{self.session_id}] Planning dialogue failed; ending workflow "
                "with FAILED status"
            )
            return "failed"
        analysis_state = state.get("analysis_state")
        if analysis_state is not None and (
            getattr(
                getattr(analysis_state, "round_loop", None),
                "user_summary_requested",
                False,
            )
            or getattr(analysis_state, "final_report_requested", False)
        ):
            logger.info(
                f"[{self.session_id}] Planning stopped with a summary request; "
                "routing to the final report"
            )
            return "report"
        if state.get("plan_approved") and state.get("plan_revision_resume"):
            logger.info(
                f"[{self.session_id}] In-scope revised text plan approved; "
                "dispatching without a user gate"
            )
            return "dispatch"
        return "review"

    def _after_review(self, state: "WorkflowState") -> str:
        """Route after user review gate.

        Outcomes:
        0. abort → generate_final_report
        1. approved + full/stage1 → bioinformatics_analysis
        2. approved + stage2 → bioinformatics_analysis
        3. approved + plan_revision_resume → bioinformatics_analysis
        4. not approved → planning_dialogue

        plan_revision_resume is a one-shot flag: cleared as soon as we route on
        it so a stale True doesn't mis-route subsequent re-entries.
        """
        if state.get("failed_node") == "planning_dialogue":
            logger.error(
                f"[{self.session_id}] Plan review cannot continue after planning "
                "failure; ending with FAILED status"
            )
            return "failed"
        if state.get("plan_scope_save_failed"):
            logger.error(
                f"[{self.session_id}] Plan scope decision could not be persisted; "
                "stopping before another model request"
            )
            return "failed"
        if state.get("plan_scope_waiting_for_input"):
            logger.info(
                f"[{self.session_id}] Plan scope evidence is missing; waiting for "
                "real input instead of starting planning again"
            )
            return "wait_input"
        if state.get("should_continue") is False and not state.get("plan_approved"):
            logger.info(
                f"[{self.session_id}] Planning aborted (should_continue=False, no plan), "
                "routing to final report"
            )
            return "abort"
        if state.get("plan_approved"):
            stage = state.get("planning_stage", "full")
            revision_resume = state.get("plan_revision_resume", False)
            if revision_resume:
                state["plan_revision_resume"] = False
            if stage == "stage2":
                return "approved_stage2"
            if revision_resume:
                return "approved_revision"
            return "approved"
        return "revise"

    def _after_bioinformatics(self, state: "WorkflowState") -> str:
        """Route after bioinformatics execution."""
        if state.get("execution_revision_save_failed"):
            logger.error(
                f"[{self.session_id}] Execution revision decision was not "
                "persisted; ending without scheduling another model request"
            )
            return "failed"
        if state.get("bioinformatics_early_return") in {
            "execution_request_blocked", "execution_attempt_persistence_failed",
        }:
            # The node returned normally, so with_retry has already cleared
            # failed_node; the explicit early-return reason is the only fact
            # that keeps the run from continuing into synthesis.
            logger.error(
                f"[{self.session_id}] Bioinformatics returned early at "
                f"'{state.get('bioinformatics_early_return')}'; ending before "
                "result collection or synthesis"
            )
            return "failed"
        if state.get("should_continue") is False and state.get("failed_node"):
            logger.error(
                f"[{self.session_id}] Bioinformatics stopped at "
                f"'{state.get('failed_node')}' without a schedulable "
                "continuation"
            )
            return "failed"
        if (
            state.get("bioinformatics_early_return")
            == "execution_revision_budget_exhausted"
        ):
            logger.error(
                f"[{self.session_id}] Bioinformatics ended without a schedulable "
                "continuation; ending before success synthesis"
            )
            return "failed"
        analysis_state = state.get("analysis_state")
        if analysis_state is not None and getattr(
            getattr(analysis_state, "round_loop", None),
            "pending_mid_batch_park_id", None,
        ):
            return "mid_batch_park"
        if state.get("_resume_loop_target") == "run_budget_gate":
            return "run_budget_gate"
        # Check for mid-execution plan revision
        if state.get("plan_revision_needed"):
            return "plan_revision"
        # Check for stage transition
        stage = state.get("planning_stage", "full")
        if stage == "stage2":
            if state.get("plan_approved"):
                return "continue_to_synthesis"
            return "stage2_planning"
        return "continue_to_synthesis"

    def _after_run_budget_gate(self, state: "WorkflowState") -> str:
        target = str(state.get("_resume_loop_target") or "initialize_round")
        if target not in {
            "initialize_round", "bioinformatics_analysis", "planning_dialogue",
            "integration_synthesis", "generate_final_report",
        }:
            target = "initialize_round"
        return target

    def _should_continue_after_init(self, state: "WorkflowState") -> str:
        """Route to report generation if user requested stop during round initialization.

        Also handles graph-node restore routing: when the session was restored
        from a snapshot with a declared next_node, route directly to that node
        instead of following the default pi_planning → biochemistry pipeline.
        """
        if state.get("human_stop_requested", False):
            logger.info(f"[{self.session_id}] Stop requested during init, routing to final report")
            return "stop"
        if state.get("_resume_round_gate"):
            logger.info(
                f"[{self.session_id}] Durable round-stop recommendation → "
                "existing round gate"
            )
            return "round_gate"
        loop_target = state.get("_resume_loop_target")
        if loop_target:
            logger.info(
                f"[{self.session_id}] Durable loop entry → {loop_target}"
            )
            return f"route_{loop_target}"
        if state.get("should_continue") is False:
            logger.info(f"[{self.session_id}] should_continue=False after init, routing to final report")
            return "stop"
        # Graph-node restore: route directly to the declared next node.
        next_node = state.get("_restore_resume_node")
        if next_node is not None:
            logger.info(f"[{self.session_id}] Graph-node restore → routing to {next_node}")
            return f"route_{next_node}"
        return "continue"

    def _after_pi_planning(self, state: "WorkflowState") -> str:
        """Route after pi_planning: finalize if PI chose 0 integration directions,
        otherwise continue to agent pipeline."""
        analysis_state = state.get("analysis_state")
        if analysis_state and getattr(analysis_state, "final_report_requested", False):
            logger.info(f"[{self.session_id}] pi_planning: final_report_requested set, routing to finalize")
            return "finalize"
        return "continue"

    def _after_input_wait(self, state: "WorkflowState") -> str:
        if state.get("plan_scope_waiting_for_input"):
            return "resume_planning" if state.get("should_continue") else "stop"
        return self._should_continue(state)

    def _should_continue(self, state: "WorkflowState") -> str:
        """Determine if analysis should continue"""
        analysis_state = state["analysis_state"]
        stop = getattr(
            getattr(analysis_state, "round_loop", None),
            "round_stop_recommendation",
            None,
        )
        stop_matches_round = bool(
            stop is not None
            and not stop.consumed
            and int(stop.round_number or 0) == int(analysis_state.current_round or 0)
            and str(stop.lineage_id or "main")
            == str(getattr(analysis_state, "restore_branch_id", None) or "main")
        )
        # Routing only reads the persisted facts.  The gate answer owner (or
        # the lifecycle Stop owner) consumes the recommendation in the same
        # save as the decision; a router that consumed it would make the same
        # input mutate state on every call.
        # Check if human requested stop (processed by PI Agent)
        if state.get("human_stop_requested", False):
            logger.info(f"[{self.session_id}] Stopping: human stop requested")
            return "stop"

        # Check explicit should_continue flag (set by human intervention)
        if state.get("should_continue") is False:
            logger.info(f"[{self.session_id}] Stopping: should_continue flag is False")
            return "stop"

        # The round-gate owner already committed this transition before the
        # router selected the next node.
        if state.get("resume_stage2_same_round"):
            return "resume_stage2"

        # A Stage 1 end_analysis recommendation parks at the ordinary round
        # gate.  The gate answer owner is the only component allowed to commit
        # the same-round Stage 2 transition; the router must never consume the
        # stop or clear the plan itself.  A missing durable flag here means the
        # answer was not committed, so fail closed instead of routing a
        # half-applied transition.
        if (
            stop_matches_round
            and stop is not None
            and stop.resume_stage == "stage2"
            and not state.get("human_stop_requested", False)
        ):
            raise RuntimeError(
                "The Stage 1 same-round continuation was not durably committed "
                "before routing; no state was changed."
            )

        # A failed core Exploration result is a technical stop.  Keep this
        # decision tied to the objective result itself because later nodes may
        # clear ``failed_node`` while preserving the failed Bioinformatics
        # payload; Innovation retains its existing direction-batch routing.
        if (
            getattr(analysis_state, "analysis_phase", None)
            == AnalysisPhase.EXPLORATION
            and isinstance(state.get("bioinformatics_result"), dict)
            and state["bioinformatics_result"].get("status") == "failed"
        ):
            logger.info(
                f"[{self.session_id}] Stopping: Exploration Bioinformatics "
                "result failed"
            )
            return "stop"

        # Integration-loop guard (spec §9.2): never hard-stop on max_rounds while
        # an integration round is pending, the active direction batch still has
        # an unattempted direction, or we are parked at the integration gate.
        # Loop termination is governed by the integration gate and cycle cap.
        from .direction_coverage import (
            active_batch_has_unattempted_directions,
            active_batch_incomplete,
            active_batch_ready_for_integration,
            at_integration_gate,
            awaiting_integration_direction,
        )
        if (getattr(analysis_state, "pending_integration", False)
                or active_batch_has_unattempted_directions(analysis_state)
                or active_batch_ready_for_integration(analysis_state)
                or at_integration_gate(analysis_state)
                or awaiting_integration_direction(analysis_state)):
            logger.info(f"[{self.session_id}] Integration loop active; bypassing max_rounds stop")
            return "continue"

        # The batch was attempted but still lacks coverage-eligible evidence.
        # Stop launching directionless rounds and proceed to PI-owned report
        # generation, where the gap is recorded as an observation.
        if active_batch_incomplete(analysis_state):
            logger.info(
                f"[{self.session_id}] Stopping: active direction batch exhausted "
                "with incomplete evidence"
            )
            return "stop"

        # Check max rounds (use state.max_rounds if valid, otherwise config default)
        # max_rounds <= 0 means use config default; max_rounds > 0 is user-specified limit
        max_rounds = analysis_state.max_rounds if analysis_state.max_rounds > 0 else self.config.max_rounds
        # Ensure max_rounds is always at least 1 to prevent infinite loops
        max_rounds = max(1, max_rounds)
        if analysis_state.current_round >= max_rounds:
            logger.info(f"[{self.session_id}] Stopping: reached max rounds ({max_rounds})")
            return "stop"

        # Check if forced to stop
        if analysis_state.status == TaskStatus.PAUSED:
            logger.info(f"[{self.session_id}] Stopping: analysis is paused")
            return "stop"

        logger.info(f"[{self.session_id}] Continuing analysis (round {analysis_state.current_round}/{max_rounds})")
        return "continue"

    def _route_from_restore_entry(self, state: "WorkflowState") -> str:
        """Route from the ``restore_entry`` node based on the entry plan.

        Reads the ``_restore_entry_plan`` field set by ``_restore_entry()``
        in ``core.py`` to determine the target node.

        Outgoing routes:
        - ``route_initialize_round`` — normal / explicit_start → normal flow
        - ``route_generate_final_report`` — terminal / idle stop
        - ``route_<node>`` — graph_node → direct jump
        - ``route_wait_for_user_input`` — semantic_gate → waiting state
        """
        plan = state.get("_restore_entry_plan", {})
        intent = plan.get("intent", "normal")

        if intent == "idle":
            logger.info(
                f"[{self.session_id}] restore_entry intent=idle → hold (END)"
            )
            return "hold"

        if intent == "terminal":
            logger.info(
                f"[{self.session_id}] restore_entry intent=terminal → hold (END)"
            )
            return "hold"

        if intent in ("normal", "explicit_start"):
            logger.info(
                f"[{self.session_id}] restore_entry intent={intent} → "
                "initialize_round"
            )
            return "route_initialize_round"

        target = plan.get("target_node", "")
        if target:
            logger.info(
                f"[{self.session_id}] restore_entry intent={intent} → {target}"
            )
            return f"route_{target}"

        # Fallback for terminal with no explicit target.
        logger.info(
            f"[{self.session_id}] restore_entry intent={intent} (no target) → "
            "initialize_round"
        )
        return "route_initialize_round"

    def _check_convergence_condition(self, state: "WorkflowState") -> str:
        """Three-way routing for the integration loop (spec §9.2):
        integrate | continue | stop. Reuses shared predicates while preserving
        the capped-integration stop contract that _should_continue cannot express
        by itself because pending_integration bypasses max_rounds there."""
        if "analysis_state" not in state:
            return "continue"
        analysis_state = state["analysis_state"]
        if state.get("human_stop_requested", False) or state.get("should_continue") is False:
            return "stop"
        if analysis_state.status == TaskStatus.PAUSED:
            return "stop"
        from .direction_coverage import (
            active_batch_has_unattempted_directions,
            active_batch_incomplete,
            active_batch_ready_for_integration,
            awaiting_integration_direction,
        )
        cap_reached = (
            getattr(analysis_state, "integration_cycle", 0)
            >= getattr(analysis_state, "max_integration_cycles", 3)
        )
        if awaiting_integration_direction(analysis_state):
            return "stop" if cap_reached else "continue"
        # An integration cycle is pending and we still have budget → integrate.
        if (
            getattr(analysis_state, "pending_integration", False)
            or active_batch_ready_for_integration(analysis_state)
        ) and not cap_reached:
            return "integrate"
        # Once the integration cycle cap is reached, stop even if
        # pending_integration remains true; _should_continue would otherwise
        # return "continue" due to its integration-loop max_rounds bypass.
        if cap_reached and (
            getattr(analysis_state, "pending_integration", False)
            or active_batch_ready_for_integration(analysis_state)
        ):
            return "stop"
        if active_batch_has_unattempted_directions(analysis_state):
            return "continue"
        if active_batch_incomplete(analysis_state):
            return "stop"
        return self._should_continue(state)
