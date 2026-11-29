"""Bioinformatics workflow-node phases behind AgentNodesMixin."""
from __future__ import annotations

import asyncio
from copy import deepcopy

from ..helpers import (
    MAX_EXECUTION_REVISION_ATTEMPTS,
    WorkflowTerminatedError,
    acknowledge_execution_request,
    begin_execution_request,
    consume_execution_revision_attempt,
    ensure_execution_attempt_id,
    execution_revision_budget,
    last_execution_attempt_id,
    mark_execution_attempt_outcome,
    pending_execution_request,
)


def _execution_cache_key(analysis_state, planning_stage):
    import json

    return "bioinformatics_execution:" + json.dumps([
        analysis_state.restore_branch_id or "main", analysis_state.current_round,
        getattr(analysis_state.current_plan, "id", None), planning_stage,
    ])


def bind_facade(facade) -> None:
    globals().update(
        {name: value for name, value in vars(facade).items() if not name.startswith("__")}
    )

async def start_bioinformatics_analysis(self, state):
    self._current_graph_state = state
    analysis_state = state["analysis_state"]

    skip = await self._require_core_agent(state, "bioinformatics", "bioinformatics_analysis")
    if skip is not None:
        return skip

    cached = cache_hit(analysis_state, AgentType.BIOINFORMATICS)
    if cached is not None:
        logger.info(f"[{self.session_id}] bioinformatics cache hit, skipping re-execution")
        await self._send_message("result", cached, AgentType.BIOINFORMATICS)
        # If the cached result was from stage2, the normal path would have
        # transitioned planning_stage to "full". Carry that forward here so
        # downstream routing (_after_bioinformatics) sees the correct stage.
        result_state = {
            **state,
            "analysis_state": analysis_state,
            "bioinformatics_result": cached,
            "failed_node": None,
        }
        planning_stage = state.get("planning_stage", "full")
        if planning_stage == "stage2":
            result_state["planning_stage"] = "full"
            result_state["planning_context"] = None
        return result_state

    logger.info(f"[{self.session_id}] Starting bioinformatics analysis")
    seq_files = analysis_state.get_files_by_section("sequencing")
    logger.info(f"[{self.session_id}] Sequencing files: {len(seq_files)}")

    await self._send_message("status", "Starting bioinformatics analysis...", AgentType.BIOINFORMATICS)

    # Check if data is available
    if not analysis_state.has_sequencing_data():
        waiting_result = {"findings": [], "status": "waiting_data"}
        await self._send_message(
            "result",
            {"message": "Please upload sequencing data first", "findings": []},
            AgentType.BIOINFORMATICS
        )
        cache_store(analysis_state, AgentType.BIOINFORMATICS, waiting_result)
        return {
            **state,
            "analysis_state": analysis_state,
            "bioinformatics_result": waiting_result
        }

    return {"_continue": analysis_state}

async def prepare_bioinformatics_instruction(self, state, analysis_state):
    # Planning stage support: filter tasks and adjust instructions based on stage
    planning_stage = state.get("planning_stage", "full")
    self._current_analysis_state = analysis_state
    self._current_graph_state = state

    if cache_hit(analysis_state, _execution_cache_key(analysis_state, planning_stage)):
        return {
            "state": state, "analysis_state": analysis_state,
            "planning_stage": planning_stage, "instruction": "",
            "max_steps": 0,
        }

    # Detect resume: a non-completed checkpoint for this round+stage means a
    # prior run already started the autonomous loop (e.g. it failed and the
    # user clicked Retry on the LLM-failure gate). On resume the agent restores
    # the conversation from the checkpoint and ignores the instruction we build
    # here, so the PI planning prelude — goal definition, task refinement, and
    # the heavy pre-execution snapshot — is pure waste and re-triggers PI LLM
    # calls. Skip it and go straight back into the autonomous loop. The
    # planning_stage argument prevents a stale stage1 checkpoint (same round)
    # from being treated as resumable once stage2 begins.
    resuming = await self.bioinformatics_agent.has_resumable_checkpoint(
        analysis_state, planning_stage
    )
    if resuming:
        logger.info(
            f"[{self.session_id}] Resumable checkpoint detected — "
            f"skipping PI planning prelude and resuming autonomous analysis"
        )

    # Incorporate human guidance from workflow state (set by _initialize_round)
    human_guidance = ""
    if state.get("human_guidance"):
        human_guidance = f"\n\nHuman researcher guidance: {state['human_guidance']}"

    # Step 1: PI provides analysis goals
    if not resuming:
        await self._send_message("status", "PI is defining analysis goals...", AgentType.PI)

    # Get PI instructions from workflow state
    pi_instructions = state.get("pi_instructions", {})
    bioinf_tasks = pi_instructions.get("bioinformatics_tasks", [])
    merge_strategy = pi_instructions.get("merge_strategy", "")
    cluster_comparison_strategy = pi_instructions.get("cluster_comparison_strategy", "")

    # Stage1 task filtering: only QC + clustering + annotation tasks
    if planning_stage == "stage1":
        stage1_tasks = [t for t in bioinf_tasks if _has_stage1_keyword(_get_task_text(t))]
        if not stage1_tasks:
            stage1_tasks = [
                "Execute scRNA-seq QC, clustering, and cell type annotation"
            ]
        bioinf_tasks = stage1_tasks
    elif planning_stage == "stage2":
        # The user-reviewed stage2 plan lives in current_plan; pi_instructions
        # bioinformatics_tasks were cleared by _reset_pi_instructions_for_stage2.
        # Recover the executable tasks from the approved plan so the agent runs
        # what the user reviewed instead of falling back to default goals.
        plan = analysis_state.current_plan
        if plan and getattr(plan, "steps", None):
            bioinf_tasks = [
                (f"{s.title}: {s.method}" if s.method else s.title)
                for s in plan.steps if getattr(s, "title", "")
            ]

    # Dynamic PI planning: refine bioinformatics tasks based on completed results
    # (skipped on resume — the refined instruction would be discarded anyway)
    overview = pi_instructions.get("overview", "")
    if overview and not resuming:
        completed = self._collect_current_round_results(state)
        if completed:
            await self._send_message("status", "PI is refining bioinformatics tasks...", AgentType.PI)
            bioinf_tasks = await self.pi_agent.plan_agent_tasks(
                agent_name="bioinformatics",
                original_tasks=bioinf_tasks,
                completed_results=completed,
                overall_strategy=overview,
                research_objective=analysis_state.initial_instruction,
                state=analysis_state,
            )

    # Build previous findings and code history context for round 2+
    previous_bio_findings = self._build_previous_findings_context(analysis_state, "bioinformatics")
    code_history_context = ""
    if analysis_state.current_round > 1:
        code_history_context = self._build_code_history_summary(analysis_state)

    # Include current round pathology findings if available
    pathology_context = ""
    pathology_result = state.get("pathology_result")
    if pathology_result and pathology_result.get("findings"):
        path_findings = pathology_result["findings"][:5]
        pathology_context = (
            "\n\nCurrent round pathology findings:\n"
            + "\n".join(f"- {f}" for f in path_findings)
        )

    # Include current round biochemistry findings if available
    biochemistry_context = ""
    biochemistry_result = state.get("biochemistry_result")
    if biochemistry_result and biochemistry_result.get("findings"):
        biochem_findings = biochemistry_result["findings"][:5]
        biochemistry_context = (
            "\n\nCurrent round biochemistry findings:\n"
            + "\n".join(f"- {f}" for f in biochem_findings)
        )

    # Build comprehensive instruction for bioinformatics agent
    # Phase-aware instruction for bioinformatics agent
    # Detect data types for dynamic instruction (single pass)
    has_scrna = analysis_state.has_scrnaseq()
    has_bulk = analysis_state.has_bulk_rnaseq()
    if has_bulk:
        from backend.services.bulk_input_profile import ensure_bulk_input_profiles

        ensure_bulk_input_profiles(analysis_state)
    phase_instruction = build_phase_instruction(
        planning_stage=planning_stage,
        analysis_phase=analysis_state.analysis_phase.value,
        has_bulk=has_bulk, has_scrna=has_scrna,
        direction=analysis_state.current_round_direction or "",
    )
    design_facts = sequencing_design_instruction(analysis_state)

    # Build merge strategy context from PI instructions
    merge_context = ""
    if merge_strategy:
        merge_context += f"\n\nPI's cluster merge strategy:\n{merge_strategy}"
    if cluster_comparison_strategy:
        merge_context += f"\n\nPI's cluster comparison strategy:\n{cluster_comparison_strategy}"

    if has_scrna and has_bulk:
        data_desc = "single-cell RNA-seq and bulk RNA-seq"
    elif has_bulk:
        data_desc = "bulk RNA-seq"
    else:
        data_desc = "single-cell RNA-seq"

    if bioinf_tasks:
        goals_text = "\n".join(f"- {task}" for task in _normalize_tasks(bioinf_tasks))
    elif has_bulk and not has_scrna:
        goals_text = (
            "- Execute the PI-approved bulk objectives. Treat the Host input profile "
            "as facts; PI owns the question and claim level, while Bioinformatics "
            "selects and records the method and implementation details"
        )
    elif has_bulk and has_scrna:
        goals_text = (
            "- Execute the PI-approved single-cell and bulk objectives. PI decides "
            "which cross-modal questions and claim levels are justified; "
            "Bioinformatics selects and records compatible methods and details"
        )
    else:
        goals_text = "- Perform standard scRNA-seq analysis pipeline"

    instruction = f"""Analyze {data_desc} data for project: {analysis_state.name}

Research context: {analysis_state.initial_instruction}
{phase_instruction}

Measured sequencing-design facts for PI-owned scientific judgment:
{design_facts or "No additional measured sequencing-design facts."}

PI's analysis goals for this round:
{goals_text}
{merge_context}
{human_guidance}
{pathology_context}
{biochemistry_context}
{previous_bio_findings}
{code_history_context}

This is Round {analysis_state.current_round}. The Jupyter kernel retains all variables from previous rounds.
Follow PI's specific goals above. Reuse completed QC, clustering, and annotation unless the approved plan explicitly requests revision. Data changes alone do not require repetition.
Call report_findings ONLY after completing ALL assigned tasks above."""

    # On resume the agent restores its own conversation from the checkpoint,
    # so showing this freshly-built (and discarded) instruction would mislead.
    if not resuming:
        await self._send_message("prompt", instruction, AgentType.PI)

    # Step 2: Bioinformatics agent runs autonomously with figure review support
    await self._send_message("status", "Bioinformatics agent is running autonomous analysis...", AgentType.BIOINFORMATICS)

    # Reset supervisor state for this round
    self.ensure_agent_ready("supervisor")
    if self.supervisor_agent:
        self.supervisor_agent.reset_for_round(planning_stage=planning_stage)

    # Set current state references for _pi_callback plan deviation detection
    self._current_analysis_state = analysis_state
    self._current_graph_state = state

    # Open the round for artifact-staleness purposes. Everything that writes
    # a figure or table into the workspace runs below this line, so this is
    # the boundary `unchanged_artifact_stems` needs in order to blacklist
    # only what this round produced. It cannot be derived from
    # analysis_log: the agent accumulates its steps locally and they are
    # merged and stamped with round_number further down this same method,
    # i.e. never while the round is still running. Idempotent per round, so
    # stage 2 keeps stage 1's stamp — a stage-2 normalization does
    # invalidate a figure stage 1 drew.
    record_round_start(analysis_state)

    max_steps = self.config.bioinfo_max_steps
    return {
        "state": state, "analysis_state": analysis_state,
        "planning_stage": planning_stage, "instruction": instruction,
        "max_steps": max_steps,
    }

def _execution_attempt_snapshot(analysis_state) -> dict:
    """Snapshot every field the pre-request decision may mutate."""
    defaults = {
        "execution_revision_attempts": {},
        "execution_attempt_active": {},
        "execution_attempt_ledger": {},
        "execution_attempt_last": {},
        "execution_revision_notes": [],
    }
    snapshot = {
        name: deepcopy(
            getattr(analysis_state, name, default)
            if getattr(analysis_state, name, None) is not None
            else default
        )
        for name, default in defaults.items()
    }
    snapshot["state_version"] = int(
        getattr(analysis_state, "state_version", 0) or 0
    )
    snapshot["last_sync_timestamp"] = getattr(
        analysis_state, "last_sync_timestamp", None
    )
    snapshot["status"] = getattr(analysis_state, "status", None)
    return snapshot


def _restore_execution_attempt_snapshot(analysis_state, snapshot: dict) -> None:
    for name in (
        "execution_revision_attempts",
        "execution_attempt_active",
        "execution_attempt_ledger",
        "execution_attempt_last",
        "execution_revision_notes",
    ):
        if name in snapshot:
            setattr(analysis_state, name, deepcopy(snapshot[name]))
    if "state_version" in snapshot:
        analysis_state.state_version = snapshot["state_version"]
    if snapshot.get("last_sync_timestamp") is not None:
        analysis_state.last_sync_timestamp = snapshot["last_sync_timestamp"]
    if snapshot.get("status") is not None:
        analysis_state.status = snapshot["status"]


async def _persist_execution_decision(self, analysis_state, change_type: str) -> None:
    """Persist the budget/failure/source/next-action decision durably."""
    sync = getattr(self, "_send_state_sync", None)
    if callable(sync):
        await sync(analysis_state, change_type, raise_on_save_error=True)
        return
    callback = getattr(self, "state_callback", None)
    if callable(callback):
        outcome = callback(analysis_state, force=True)
        if asyncio.iscoroutine(outcome) or hasattr(outcome, "__await__"):
            outcome = await outcome
        if outcome is not True:
            raise RuntimeError("State callback did not acknowledge persistence")
        return
    from ...services.session_store import async_save_session

    saved = await async_save_session(
        str(analysis_state.id), analysis_state, force=True
    )
    if saved is False:
        raise RuntimeError("Session save did not acknowledge persistence")


def _stop_after_execution_persistence_failure(self, state, analysis_state, exc) -> None:
    state["execution_revision_save_failed"] = True
    state["plan_revision_needed"] = False
    state["plan_approved"] = False
    state["should_continue"] = False
    state["failed_node"] = "bioinformatics_attempt_persistence"
    logger.exception(
        "[%s] Execution decision could not be persisted; no model request was "
        "scheduled: %s",
        getattr(self, "session_id", "?"),
        exc,
    )


async def _prepare_execution_attempt(self, state, analysis_state, planning_stage: str) -> str:
    """Allocate and durably persist the attempt identity before any request."""
    snapshot = _execution_attempt_snapshot(analysis_state)
    attempt_id, _allocated = ensure_execution_attempt_id(
        analysis_state, planning_stage
    )
    begin_execution_request(analysis_state, attempt_id)
    try:
        await _persist_execution_decision(
            self, analysis_state, "execution_attempt_in_flight"
        )
    except Exception as exc:
        _restore_execution_attempt_snapshot(analysis_state, snapshot)
        _stop_after_execution_persistence_failure(
            self, state, analysis_state, exc
        )
        return ""
    return attempt_id


async def _resolve_pending_execution_request(
    self, state, analysis_state, planning_stage: str
) -> str:
    """Never resend a request whose receipt is unknown without a person.

    Returns ``proceed`` only after an explicit retry decision (or when there is
    no ambiguous request). Missing the intervention surface is a stop, not an
    implicit retry.
    """
    pending = pending_execution_request(analysis_state, planning_stage)
    if not pending:
        return "proceed"

    from ...constants import LlmFailureAction
    from ...utils.llm_client import UpstreamExhaustedError

    error = UpstreamExhaustedError(
        "A prior execution request may have been sent but no response receipt "
        "was recorded. It will not be resent automatically. Choose Retry only "
        "if you intend to start that request again, or Skip to stop.",
        agent_name="bioinformatics",
        failure_kind="execution_request_unacknowledged",
    )
    wait = getattr(self, "_wait_for_llm_intervention", None)
    if not callable(wait):
        _stop_after_execution_persistence_failure(
            self,
            state,
            analysis_state,
            RuntimeError(
                "no explicit intervention surface for an unacknowledged "
                "execution request"
            ),
        )
        return "stop"
    action = await wait(
        error,
        "bioinformatics_analysis",
        analysis_state,
        auto_retry=False,
        require_explicit_resolution=True,
    )
    attempt_id = str(pending.get("attempt_id") or "").strip()

    if action == LlmFailureAction.RETRY:
        snapshot = _execution_attempt_snapshot(analysis_state)
        acknowledge_execution_request(
            analysis_state, attempt_id, next_action="explicit_retry"
        )
        try:
            await _persist_execution_decision(
                self, analysis_state, "execution_request_retry_approved"
            )
        except Exception as exc:
            _restore_execution_attempt_snapshot(analysis_state, snapshot)
            _stop_after_execution_persistence_failure(
                self, state, analysis_state, exc
            )
            return "stop"
        return "proceed"

    if action == LlmFailureAction.TERMINATE:
        raise WorkflowTerminatedError(
            "User terminated after an unacknowledged execution request"
        )

    budget = execution_revision_budget(analysis_state, planning_stage)
    snapshot = _execution_attempt_snapshot(analysis_state)
    mark_execution_attempt_outcome(
        analysis_state,
        attempt_id or None,
        status="abandoned",
        failure_category="request_unacknowledged",
        sources=list(pending.get("sources") or []),
        next_action="manual_restart",
        budget=budget,
    )
    active = dict(
        getattr(analysis_state, "execution_attempt_active", None) or {}
    )
    active.pop(budget.key, None)
    analysis_state.execution_attempt_active = active
    try:
        await _persist_execution_decision(
            self, analysis_state, "execution_request_abandoned"
        )
    except Exception as exc:
        _restore_execution_attempt_snapshot(analysis_state, snapshot)
        _stop_after_execution_persistence_failure(
            self, state, analysis_state, exc
        )
        return "stop"
    state["execution_revision_save_failed"] = False
    state["plan_revision_needed"] = False
    state["plan_approved"] = False
    state["should_continue"] = False
    state["failed_node"] = "bioinformatics_request_unacknowledged"
    return "stop"


async def execute_bioinformatics_analysis(self, ctx):
    analysis_state = ctx["analysis_state"]
    planning_stage = ctx["planning_stage"]
    cached = cache_hit(analysis_state, _execution_cache_key(analysis_state, planning_stage))
    if cached is not None:
        from ...models.schemas import CodeExecution, DataDrivenMechanismProgram

        result = deepcopy(cached)
        result["code_history"] = [
            CodeExecution(**item) if isinstance(item, dict) else item
            for item in result.get("code_history", [])
        ]
        result["mechanism_programs"] = [
            DataDrivenMechanismProgram(**item) if isinstance(item, dict) else item
            for item in result.get("mechanism_programs", [])
        ]
        return result
    instruction = ctx["instruction"]
    max_steps = ctx["max_steps"]

    # Real entry: a request recovered from a previous process must not be
    # blindly resent. Attribution is durable in the attempt ledger, which the
    # executor also reads before its first model call.
    state = ctx.setdefault("state", {"analysis_state": analysis_state})
    decision = await _resolve_pending_execution_request(
        self, state, analysis_state, planning_stage
    )
    if decision != "proceed":
        ctx["execution_request_blocked"] = True
        return {
            "status": "request_unacknowledged",
            "findings": [],
            "figures": [],
            "mechanism_programs": [],
            "code_history": [],
            "analysis_log": [],
            "steps_executed": 0,
            "evidence_execution_ids": [],
        }

    attempt_id = await _prepare_execution_attempt(
        self, state, analysis_state, planning_stage
    )
    if not attempt_id:
        ctx["execution_attempt_persistence_failed"] = True
        return {
            "status": "attempt_persistence_failed",
            "error": "The execution attempt identity could not be persisted",
            "findings": [],
            "figures": [],
            "mechanism_programs": [],
            "code_history": [],
            "analysis_log": [],
            "steps_executed": 0,
            "evidence_execution_ids": [],
        }

    # No retry loop: a failed runtime save no longer raises for a person to
    # answer (spec 5.1). RuntimeUnavailable still propagates -- there is nothing
    # to retry when nothing was ever saved, and the route offers the re-run.
    result = await self.bioinformatics_agent.run_autonomous_analysis(
        analysis_state,
        instruction,
        max_steps=max_steps,
        figure_review_callback=self._figure_review_callback,
        supervisor_callback=self._supervisor_callback,
        planning_stage=planning_stage,  # Pass stage context to agent
    )

    return result

async def collect_bioinformatics_results(self, ctx, result):
    analysis_state = ctx["analysis_state"]
    planning_stage = ctx["planning_stage"]
    # Collect supervisor stats
    if self.supervisor_agent:
        supervision_stats = self.supervisor_agent.get_summary_stats()
        await self._send_message("supervisor_summary", json.dumps(supervision_stats), AgentType.SUPERVISOR)
        logger.info(
            f"[{self.session_id}] Supervisor: {supervision_stats['total_steps_monitored']} steps, "
            f"{supervision_stats['steps_with_technical_issues']} issues, "
            f"checkpoints: {supervision_stats['checkpoints_reached']}"
        )

    # Check result status and log accordingly
    result_status = result.get("status", "unknown")
    if result_status == "adata_source_error":
        # The durable revision decision is recorded by finalize before this
        # failure is announced. Sending it here would cross that save boundary.
        return
    if result_status == "error":
        logger.error(f"[{self.session_id}] Bioinformatics analysis failed: {result.get('error', 'Unknown error')}")
    elif result_status in ("timeout", "max_steps_reached"):
        logger.warning(f"[{self.session_id}] Bioinformatics analysis reached step limit after {result.get('steps_executed', 0)} steps")

    # Collect results
    all_findings = result.get("findings", [])
    all_figures = result.get("figures", [])

    _settlement_scope = str(result.get("executor_settlement_scope_id") or "")
    _settlement_attempt_ids = list(
        result.get("settlement_attempt_execution_ids") or []
    )
    if _settlement_scope and _settlement_attempt_ids:
        _attempt_map = dict(
            getattr(analysis_state, "bioinformatics_settlement_attempt_ids", None)
            or {}
        )
        _attempt_map[_settlement_scope] = sorted(
            set(_attempt_map.get(_settlement_scope, []))
            | set(str(item) for item in _settlement_attempt_ids if str(item))
        )
        analysis_state.bioinformatics_settlement_attempt_ids = _attempt_map

    existing_code_ids = {c.id for c in analysis_state.code_history}
    for code_exec in result.get("code_history", []):
        # Execution identity, not source text, defines evidence provenance.
        # The same code may fail first and succeed after runtime state changes;
        # collapsing by code hash would discard the successful evidence ID.
        if code_exec.id not in existing_code_ids:
            analysis_state.code_history.append(code_exec)
            existing_code_ids.add(code_exec.id)

    # Store analysis log (dedup by step id to handle node retries)
    existing_step_ids = {s.id for s in analysis_state.analysis_log}
    for step in result.get("analysis_log", []):
        if isinstance(step, dict):
            step = AnalysisStep(**step)
        if step.id not in existing_step_ids:
            step.round_number = max(analysis_state.current_round, 1)
            analysis_state.analysis_log.append(step)
            existing_step_ids.add(step.id)
    # Cap log size to prevent unbounded memory growth
    _MAX_ANALYSIS_LOG = 2000
    if len(analysis_state.analysis_log) > _MAX_ANALYSIS_LOG:
        analysis_state.analysis_log = analysis_state.analysis_log[-_MAX_ANALYSIS_LOG:]

    # Dedup publication_figures by lineage + name to handle node retries
    # without deleting the source copy retained for snapshot branches.
    seen_fig_names = {}
    for i, fig in enumerate(analysis_state.publication_figures):
        seen_fig_names[
            ((getattr(fig, "lineage_id", None) or "main"), fig.name)
        ] = i  # later index wins (keeps latest within one lineage)
    if len(seen_fig_names) < len(analysis_state.publication_figures):
        analysis_state.publication_figures = [
            analysis_state.publication_figures[i]
            for i in sorted(seen_fig_names.values())
        ]

    # Step 2a: platform-owned exploration visuals. QC, annotation, cluster,
    # batch/sample and marker baselines must not depend on the model remembering
    # to draw them. Stable names make both renderers idempotent and let a node
    # retry replace rather than duplicate an artifact. Missing optional fields
    # suppress only the panel that needs them.
    # Both stages of the exploration round, not just the first. Stage 1 and
    # Stage 2 re-enter this node with the same round number, and every
    # successful Stage-2 cell that mutates the expression representation calls
    # invalidate_current_artifacts for round 1 — which would set is_current=False
    # on a panel rendered at the end of Stage 1 and drop it from every surface
    # before `diagnostic` is ever consulted (that check is downstream of
    # is_current in is_report_eligible). Observed in session 86a9255a, where a
    # Stage-2 normalization cell invalidated the round's only round-1 figure.
    # Rendering again after Stage 2 also means every baseline describes the
    # representation the round actually ended on.
    if (
        planning_stage in ("stage1", "stage2", "full")
        and int(analysis_state.current_round or 0) <= 1
    ):
        try:
            await ensure_exploration_diagnostic_figure(
                self.bioinformatics_agent, analysis_state
            )
        except Exception as qc_diag_err:
            logger.warning(
                f"[{self.session_id}] QC diagnostic rendering skipped: {qc_diag_err!r}"
            )
        try:
            await ensure_stage1_baseline_figures(
                self.bioinformatics_agent, analysis_state
            )
        except Exception as baseline_err:
            logger.warning(
                f"[{self.session_id}] Stage 1 baseline rendering skipped: {baseline_err!r}"
            )
    elif should_render_innovation_baselines(analysis_state.current_round):
        # The same guarantee for rounds 2+. Every panel an innovation round
        # shows is otherwise the executor's own choice, so a round could
        # execute a dozen method families and register almost nothing, and
        # nothing downstream can turn a computed result into an artifact once
        # the round has settled. Rendered before the plan audit below, so the
        # PI reviews the round as it will actually be reported. Fail-soft: a
        # missing panel must never fail a completed analysis.
        try:
            await ensure_innovation_baseline_figures(
                self.bioinformatics_agent, analysis_state
            )
        except Exception as innovation_err:
            logger.warning(
                f"[{self.session_id}] Innovation baseline rendering skipped: "
                f"{innovation_err!r}"
            )

    # Adoption first. It binds workspace renders the executor produced with a
    # bare savefig to unmet plan requirements, and the plan audit below reads
    # `state.publication_figures` and nothing else — so run after it, those
    # records exist but no requirement ever consults them. That was harmless
    # only while `figure_unmet` was permanently empty; it now reaches the PI's
    # review prompt, where a round whose figures were adopted would otherwise be
    # reported as having produced none. The post-adoption `audit_figure_contract`
    # below is unaffected: it still re-reads after every workflow-owned pass.
    await self._adopt_workspace_figures(analysis_state, planning_stage)

    # Step 2b: audit the approved plan against what actually ran, then — only
    # on hard structural signals — let the PI commission a bounded repair pass.
    # Both run inside this node so the round still produces exactly one
    # RoundResult for one direction: max_rounds, the direction queue and the
    # integration bookkeeping are untouched. Neither can fail the round.
    reconciliation = await self._reconcile_plan_evidence(analysis_state, result)
    audit_summary = self._audit_round_plan_execution(
        analysis_state, result, reconciliation
    )
    review_meta, review_merge = await self._run_post_execution_review(
        analysis_state, result, audit_summary, planning_stage
    )
    if review_merge:
        all_findings, all_figures = self._merge_supplementary_into_round(
            analysis_state, result, all_findings, all_figures, review_merge
        )
        # Re-audit so the persisted plan reflects the repair, not the state
        # that triggered it.
        reconciliation = await self._reconcile_plan_evidence(
            analysis_state, result
        )
        audit_summary = self._audit_round_plan_execution(
            analysis_state, result, reconciliation
        )
        review_meta["plan_audit"] = audit_summary

    preliminary_figure_contract = audit_figure_contract(
        analysis_state,
        plan=analysis_state.current_plan,
        planning_stage=planning_stage,
    )
    # Keep the main result recoverable before entering the separate figure pass.
    # A retry of this graph node must not mistake a figure-only transcript for
    # the original analysis or lose its scientific findings.
    cache_store(
        analysis_state, _execution_cache_key(analysis_state, planning_stage),
        self._serialize_review_record({
            **result, "findings": all_findings, "figures": all_figures,
        }),
    )
    figure_followup = await self._run_figure_followup(
        analysis_state,
        preliminary_figure_contract,
        planning_stage,
    )
    for figure_name in figure_followup.get("figures", []) or []:
        if figure_name not in all_figures:
            all_figures.append(figure_name)
    checkpoint_names = [
        str(name)
        for name in (
            result.get("executor_checkpoint_name"),
            figure_followup.get("executor_checkpoint_name"),
        )
        if str(name or "")
    ]
    if checkpoint_names:
        result["executor_checkpoint_names"] = list(dict.fromkeys(checkpoint_names))

    # Re-evaluate after deterministic baselines and any supplementary work.
    # The executor's own audit was taken before these workflow-owned repair
    # paths ran, so carrying it forward would mark a figure missing even
    # after the platform generated it successfully.
    figure_contract = audit_figure_contract(
        analysis_state,
        plan=analysis_state.current_plan,
        planning_stage=planning_stage,
    )
    result["figure_contract"] = figure_contract.summary()
    review_meta = await self._finalize_review_technical_snapshots(
        analysis_state,
        review_meta,
        figure_contract_at_review=preliminary_figure_contract.summary(),
        final_figure_contract=figure_contract.summary(),
        figure_followup=figure_followup,
    )

    ctx.update(
        all_findings=all_findings, all_figures=all_figures,
        audit_summary=audit_summary, review_meta=review_meta,
        figure_contract=figure_contract, figure_followup=figure_followup,
    )

def _early_source_identity(result):
    """Extract objective source facts without parsing the failure message."""
    context = dict(result.get("plan_revision_context") or {})
    source_error = context.get("adata_source_error")
    if isinstance(source_error, dict):
        context = {**context, **source_error}
        nested = source_error.get("context")
        if isinstance(nested, dict):
            context = {**context, **nested}
    failed_source = (
        result.get("failed_source")
        or context.get("failed_source")
        or context.get("selection_error")
        or context.get("active_adata_var")
        or context.get("binding_name")
        or context.get("requested_checkpoint_id")
        or context.get("preparation_id")
        or result.get("error")
        or "unknown source"
    )
    available = (
        result.get("available_sources")
        or context.get("available_sources")
        or context.get("candidate_names")
        or context.get("available_variables")
        or []
    )
    if isinstance(available, str):
        available = [available]
    return str(failed_source), [
        str(item) for item in available if str(item)
    ]


async def finalize_bioinformatics_analysis(self, ctx, result):
    state = ctx["state"]
    analysis_state = ctx["analysis_state"]
    planning_stage = ctx.get("planning_stage", "full")
    if result.get("status") == "adata_source_error":
        failed_source, available_sources = _early_source_identity(result)
        if not available_sources:
            available_sources = [
                "checkpoint:"
                + str(getattr(record, "checkpoint_id", "") or "")
                for record in (
                    getattr(analysis_state, "adata_checkpoints", None) or []
                )
                if str(getattr(record, "status", "") or "") == "available"
                and str(getattr(record, "checkpoint_id", "") or "")
            ]
            active_var = str(
                (
                    getattr(analysis_state, "sandbox_state", None) or {}
                ).get("resolved_adata_source_context_v1", {}).get(
                    "active_adata_var"
                )
                or ""
            )
            if active_var:
                available_sources.append("variable:" + active_var)
            for preparation in (
                getattr(analysis_state, "adata_source_preparations", None) or []
            ):
                preparation_id = str(
                    getattr(preparation, "preparation_id", "") or ""
                )
                if preparation_id:
                    available_sources.append(
                        "preparation:" + preparation_id
                    )
            available_sources = list(dict.fromkeys(available_sources))
        decision_snapshot = _execution_attempt_snapshot(analysis_state)
        budget = execution_revision_budget(analysis_state, planning_stage)
        # Adata-source failure is the same bounded planning decision as an
        # incomplete execution in this round+stage. Passing False avoids the
        # old unconditional "revision" path, which spent the budget forever.
        action = decide_bioinfo_post_execution(
            planning_stage,
            False,
            result_status="adata_source_error",
            incomplete_attempts=budget.attempts,
        )
        attempt_id = str(result.get("execution_attempt_id") or "").strip()
        if not attempt_id:
            attempt_id = str(
                last_execution_attempt_id(
                    analysis_state, planning_stage
                )
                or ""
            ).strip()
        if not attempt_id:
            attempt_id, _ = ensure_execution_attempt_id(
                analysis_state, planning_stage
            )
        revision_context = dict(result.get("plan_revision_context") or {})
        revision_context.update({
            "technical_invariant": "adata_source_preparation",
            "reason": result.get("error") or "source preparation failed",
            "failure_category": "adata_source_preparation",
            "failed_source": failed_source,
            "available_sources": available_sources,
            "execution_attempt_id": attempt_id or None,
        })
        may_revise = action == "incomplete"
        spent = None
        if may_revise:
            spent = consume_execution_revision_attempt(
                analysis_state,
                planning_stage,
                attempt_id=attempt_id or None,
                failure_category="adata_source_preparation",
                sources=[failed_source, *available_sources],
                next_action="plan_revision",
            )
            may_revise = spent.consumed
        revision_context.update({
            "revision_attempt_id": attempt_id or None,
            "revision_budget_key": (
                spent.key if spent is not None else budget.key
            ),
            "revision_budget": (
                spent.to_dict() if spent is not None else budget.to_dict()
            ),
            "next_action": (
                "plan_revision" if may_revise else "wait_for_input"
            ),
        })
        result_state = {
            **state,
            "analysis_state": analysis_state,
            "bioinformatics_result": (
                result if may_revise else {
                    **dict(result),
                    "status": "failed",
                    "next_action": "wait_for_input",
                }
            ),
            "plan_revision_needed": bool(may_revise),
            "plan_revision_context": revision_context,
            "bioinformatics_early_return": (
                "adata_source_error" if may_revise
                else "execution_revision_budget_exhausted"
            ),
            "bioinformatics_failed_source": failed_source,
            "bioinformatics_available_sources": available_sources,
            "execution_revision_attempt_id": attempt_id or None,
            "execution_revision_budget_key": (
                spent.key if spent is not None else budget.key
            ),
            "execution_revision_budget": (
                spent.to_dict() if spent is not None else budget.to_dict()
            ),
        }
        if not may_revise:
            # Do not enter the success summary or synthesis for a source that
            # could not be resolved within the shared revision budget.
            mark_execution_attempt_outcome(
                analysis_state,
                attempt_id or None,
                status="budget_exhausted",
                failure_category="adata_source_preparation",
                sources=[failed_source, *available_sources],
                next_action="wait_for_input",
                budget=budget,
            )
            result_state["should_continue"] = False
            result_state["failed_node"] = "bioinformatics_analysis"
            active = dict(
                getattr(analysis_state, "execution_attempt_active", None) or {}
            )
            if active.get(budget.key) == attempt_id:
                active.pop(budget.key, None)
                analysis_state.execution_attempt_active = active
        try:
            # Budget, failure category, sources, and next action are durable
            # before the disclosure is sent and before planning can schedule
            # another model request.
            await _persist_execution_decision(
                self, analysis_state, "adata_source_revision_decision"
            )
        except Exception as exc:
            _restore_execution_attempt_snapshot(
                analysis_state, decision_snapshot
            )
            _stop_after_execution_persistence_failure(
                self, state, analysis_state, exc
            )
            return {
                **state,
                "analysis_state": analysis_state,
                "bioinformatics_result": {
                    **dict(result),
                    "status": "failed",
                    "next_action": "wait_for_input",
                },
                "plan_revision_needed": False,
                "should_continue": False,
                "failed_node": "bioinformatics_attempt_persistence",
                "execution_revision_save_failed": True,
            }
        await self._send_message(
            "error",
            "AnnData source preparation failed; the plan needs an explicit "
            "source choice before execution can continue. Failed source: "
            + failed_source
            + ". Available sources: "
            + (", ".join(available_sources) or "none recorded")
            + ". Error: "
            + str(result.get("error") or "unknown source error"),
            AgentType.BIOINFORMATICS,
        )
        cache_invalidate(analysis_state, AgentType.BIOINFORMATICS)
        self._current_graph_state = result_state
        return result_state
    all_findings = ctx["all_findings"]
    all_figures = ctx["all_figures"]
    audit_summary = ctx["audit_summary"]
    review_meta = ctx["review_meta"]
    figure_contract = ctx["figure_contract"]
    figure_followup = ctx.get("figure_followup") or {}

    # Mid-execution plan revision is signalled on the raw agent `result`. A
    # "paused_for_revision" return means the agent stopped partway through the
    # current plan — NOT a stage completion — so the stage must not advance and
    # the budget decision must be durable before planning runs.
    effective_status = result.get("status", "completed")
    plan_revision_requested = bool(result.get("plan_revision_needed"))
    settlement_status = (
        "forced_stop" if result.get("forced_stop") else effective_status
    )
    decision_snapshot = _execution_attempt_snapshot(analysis_state)
    # The counter is keyed by session branch + round + stage + logical task.
    # It bypasses check_convergence, so the old round+stage key could not
    # distinguish a restored branch or a second direction in the same stage.
    budget = execution_revision_budget(analysis_state, planning_stage)
    revision_key = budget.key
    prior_attempts = budget.attempts
    action = decide_bioinfo_post_execution(
        planning_stage,
        plan_revision_requested,
        result_status=settlement_status,
        incomplete_attempts=prior_attempts,
    )
    attempt_id = str(result.get("execution_attempt_id") or "").strip()
    if not attempt_id:
        attempt_id = str(
            last_execution_attempt_id(analysis_state, planning_stage) or ""
        ).strip()
    if not attempt_id:
        attempt_id, _ = ensure_execution_attempt_id(
            analysis_state, planning_stage
        )
    spent = None
    replay_failure = False
    failure_sources = [
        str(item)
        for item in (result.get("failure_sources") or [])
        if str(item)
    ]
    if action == "incomplete":
        spent = consume_execution_revision_attempt(
            analysis_state,
            planning_stage,
            attempt_id=attempt_id or None,
            failure_category=str(settlement_status or "incomplete"),
            sources=failure_sources,
            next_action="plan_revision",
        )
        # A redelivery of the same persisted attempt must neither charge a
        # second credit nor be promoted to a successful settlement. It also
        # must not schedule another model request; a person decides how to
        # restart it.
        if not spent.consumed:
            replay_failure = True

    revision_context = None
    if action == "revision":
        revision_context = dict(result.get("plan_revision_context") or {})
        revision_context.update({
            "reason": (
                revision_context.get("reason")
                or "Bioinformatics execution requested a plan revision."
            ),
            "failure_category": str(settlement_status or "revision"),
            "next_action": "resume_plan",
            "revision_attempt_id": attempt_id or None,
            "revision_budget_key": revision_key,
            "revision_budget": budget.to_dict(),
        })
        acknowledge_execution_request(
            analysis_state, attempt_id, next_action="resume_plan"
        )
    elif action == "incomplete" and not replay_failure:
        record = (
            getattr(analysis_state, "execution_attempt_ledger", None) or {}
        ).get(attempt_id or "") or {}
        revision_context = {
            "reason": "Bioinformatics execution did not satisfy the completion contract.",
            "result_status": effective_status,
            "figure_contract": figure_contract.summary(),
            "failure_category": str(settlement_status or "incomplete"),
            "sources": list(record.get("sources") or []),
            "next_action": "plan_revision",
            "revision_attempt_id": attempt_id or None,
            "revision_budget_key": revision_key,
            "revision_budget": (
                spent.to_dict() if spent is not None else budget.to_dict()
            ),
        }
    elif replay_failure:
        record = (
            getattr(analysis_state, "execution_attempt_ledger", None) or {}
        ).get(attempt_id or "") or {}
        revision_context = {
            "reason": (
                "The same execution failure was redelivered after its revision "
                "credit had already been spent."
            ),
            "result_status": effective_status,
            "failure_category": str(
                record.get("failure_category")
                or settlement_status
                or "incomplete"
            ),
            "sources": list(record.get("sources") or []),
            "next_action": "manual_review",
            "revision_attempt_id": attempt_id or None,
            "revision_budget_key": revision_key,
            "revision_budget": (
                spent.to_dict() if spent is not None else budget.to_dict()
            ),
            "replayed_failure": True,
        }
        mark_execution_attempt_outcome(
            analysis_state,
            attempt_id or None,
            status="failed",
            failure_category=revision_context["failure_category"],
            sources=revision_context["sources"],
            next_action="manual_review",
            budget=spent if spent is not None else budget,
        )
        ledger = dict(
            getattr(analysis_state, "execution_attempt_ledger", None) or {}
        )
        if attempt_id and isinstance(ledger.get(attempt_id), dict):
            ledger[attempt_id]["replay_detected"] = True
            analysis_state.execution_attempt_ledger = ledger
        active = dict(
            getattr(analysis_state, "execution_attempt_active", None) or {}
        )
        if active.get(revision_key) == attempt_id:
            active.pop(revision_key, None)
            analysis_state.execution_attempt_active = active

    status_was_unclean = str(settlement_status or "").strip().lower() not in (
        "completed",
        "partial",
    )
    if action in ("stage1_complete", "complete") and attempt_id:
        mark_execution_attempt_outcome(
            analysis_state,
            attempt_id,
            status=(
                "settled_degraded" if status_was_unclean else "completed"
            ),
            failure_category=(
                str(settlement_status) if status_was_unclean else None
            ),
            sources=failure_sources if status_was_unclean else [],
            next_action="settle",
            budget=budget,
        )
        active = dict(
            getattr(analysis_state, "execution_attempt_active", None) or {}
        )
        if active.get(revision_key) == attempt_id:
            active.pop(revision_key, None)
            analysis_state.execution_attempt_active = active

    try:
        # Save budget, failure category, sources, and next_action before any
        # notification or model request. A failed save rolls back the
        # in-process decision and stops scheduling.
        await _persist_execution_decision(
            self,
            analysis_state,
            (
                "execution_revision_replayed"
                if replay_failure else "execution_revision_decision"
            ),
        )
    except Exception as exc:
        _restore_execution_attempt_snapshot(analysis_state, decision_snapshot)
        _stop_after_execution_persistence_failure(
            self, state, analysis_state, exc
        )
        return {
            **state,
            "analysis_state": analysis_state,
            "bioinformatics_result": {
                **dict(result),
                "status": "failed",
                "next_action": "wait_for_input",
            },
            "plan_revision_needed": False,
            "should_continue": False,
            "failed_node": "bioinformatics_attempt_persistence",
            "execution_revision_attempt_id": attempt_id or None,
            "execution_revision_budget_key": revision_key,
            "execution_revision_budget": (
                spent.to_dict() if spent is not None else budget.to_dict()
            ),
            "execution_revision_save_failed": True,
        }

    if replay_failure:
        await self._send_message(
            "error",
            "The same bioinformatics execution failure was redelivered. Its "
            "revision credit was already spent and no new model request was "
            "scheduled. Restart the execution explicitly to make a real new "
            "attempt.",
            AgentType.BIOINFORMATICS,
        )
        cache_invalidate(
            analysis_state, _execution_cache_key(analysis_state, planning_stage)
        )
        result_state = {
            **state,
            "analysis_state": analysis_state,
            "bioinformatics_result": {
                **dict(result),
                "status": "failed",
                "next_action": "manual_review",
            },
            "plan_revision_needed": False,
            "plan_revision_context": revision_context,
            "execution_revision_attempt_id": attempt_id or None,
            "execution_revision_budget_key": revision_key,
            "execution_revision_budget": (
                spent.to_dict() if spent is not None else budget.to_dict()
            ),
            "should_continue": False,
            "failed_node": "bioinformatics_execution_replay",
            "execution_revision_save_failed": False,
        }
        self._current_graph_state = result_state
        return result_state

    if action in ("revision", "incomplete"):
        # Stay in the current stage and keep current_plan intact: after the
        # revision is approved the agent resumes this same plan from its
        # checkpoint. Do NOT cache the partial result and do NOT advance.
        if action == "incomplete":
            if str(effective_status or "").lower() == "error":
                await self._send_message(
                    "error",
                    "Bioinformatics analysis encountered an error: "
                    + str(result.get("error") or "Unknown error"),
                    AgentType.BIOINFORMATICS,
                )
            else:
                await self._send_message(
                    "status",
                    "Bioinformatics execution did not satisfy the completion "
                    f"contract; scheduling plan revision "
                    f"{spent.attempts if spent is not None else prior_attempts}"
                    f"/{MAX_EXECUTION_REVISION_ATTEMPTS}.",
                    AgentType.BIOINFORMATICS,
                )
        cache_invalidate(analysis_state, AgentType.BIOINFORMATICS)
        # The pre-revision execution result must not be replayed by the next
        # executor entry. Invalidate the scoped execution key as well as the
        # round-level agent entry.
        cache_invalidate(
            analysis_state,
            _execution_cache_key(analysis_state, planning_stage),
        )
        result_state = {
            **state,
            "analysis_state": analysis_state,
            "bioinformatics_result": result,
            "plan_revision_needed": True,
            "plan_revision_context": revision_context,
            "execution_revision_attempt_id": attempt_id or None,
            "execution_revision_budget_key": revision_key,
            "execution_revision_budget": (
                spent.to_dict() if spent is not None else budget.to_dict()
            ),
            "execution_revision_save_failed": False,
        }
        self._current_graph_state = result_state
        return result_state

    # Step 3: PI summarizes results. This is now after the durable revision
    # decision, so a save failure above cannot trigger a model request.
    if status_was_unclean:
        await self._send_message(
            "status",
            "Bioinformatics execution settled as degraded after the bounded "
            f"revision budget was spent ({prior_attempts}/"
            f"{MAX_EXECUTION_REVISION_ATTEMPTS}); proceeding with partial "
            "results.",
            AgentType.BIOINFORMATICS,
        )
    await self._send_message("status", "PI is reviewing analysis results...", AgentType.PI)

    summary = await self.pi_agent.summarize_bioinformatics_analysis(
        analysis_state,
        [{"findings": all_findings, "figures": all_figures}]
    )

    final_result = {
        "findings": all_findings,
        "finding_records": list(result.get("finding_records") or []),
        "figures": all_figures,
        "summary": summary,
        "steps_executed": result.get("steps_executed", 0),
        "status": effective_status,
        "mechanism_programs": result.get("mechanism_programs", []),
        # Evidence binding must survive this dict. It is read by three
        # consumers that all fail silently without it: the completeness gate in
        # derive_round_completion_status (which withholds direction-coverage
        # eligibility from a round whose findings are not bound to successful
        # executions), the evidence note handed to the PI at synthesis, and the
        # report's hedging. Dropping the keys made every round look verified,
        # because each of those consumers tests `is False` and an absent key
        # reads as None.
        "evidence_verified": result.get("evidence_verified"),
        "evidence_linked_count": result.get("evidence_linked_count"),
        "evidence_total_count": result.get("evidence_total_count"),
        "evidence_gate_degraded": bool(
            result.get("evidence_gate_degraded")
            or any(
                item.get("forced_release")
                for item in result.get("evidence_gate_findings") or []
                if isinstance(item, dict)
            )
        ),
        "evidence_execution_ids": list(result.get("evidence_execution_ids") or []),
        "evidence_gate_findings": list(result.get("evidence_gate_findings") or []),
        # The executing agent's own view of what is left undone. It is present
        # in every real report_findings call and used to be dropped here, so
        # the PI synthesizing the round never saw it.
        "agent_suggestions": self._collect_agent_suggestions(result),
        "plan_audit": audit_summary,
        "post_execution_review": review_meta,
        "figure_contract": figure_contract.summary(),
        "figure_followup": figure_followup,
        # Executor/source continuation identity must survive this explicit
        # allowlist; otherwise boundary settlement cannot see scopes, attempt
        # IDs, or the resolved source context after a node boundary.
        "executor_run_kind": result.get("executor_run_kind"),
        "executor_run_scope_id": result.get("executor_run_scope_id"),
        "executor_settlement_scope_id": result.get("executor_settlement_scope_id"),
        "supplementary_request_id": result.get("supplementary_request_id"),
        "attempt_execution_ids": list(result.get("attempt_execution_ids") or []),
        "execution_attempt_id": result.get("execution_attempt_id"),
        "settlement_attempt_execution_ids": list(
            result.get("settlement_attempt_execution_ids") or []
        ),
        "resolved_adata_source_context": dict(
            result.get("resolved_adata_source_context") or {}
        ),
        "executor_checkpoint_name": result.get("executor_checkpoint_name"),
        "executor_checkpoint_names": list(
            result.get("executor_checkpoint_names") or []
        ),
    }

    _saved_fig_count = count_saved_figures(result.get("analysis_log", []))
    logger.info(f"[{self.session_id}] Bioinformatics analysis completed: {len(all_findings)} findings, {len(all_figures)} inline figures, {_saved_fig_count} saved figures, {result.get('steps_executed', 0)} steps")

    await self._send_message(
        "result",
        {
            "findings": all_findings,
            "finding_records": final_result["finding_records"],
            "summary": summary,
            "steps_executed": result.get("steps_executed", 0),
            "evidence_verified": final_result["evidence_verified"],
            "evidence_linked_count": final_result["evidence_linked_count"],
            "evidence_total_count": final_result["evidence_total_count"],
            "evidence_gate_degraded": final_result["evidence_gate_degraded"],
            "evidence_execution_ids": final_result["evidence_execution_ids"],
            "evidence_gate_findings": final_result["evidence_gate_findings"],
        },
        AgentType.BIOINFORMATICS
    )

    analysis_state.add_message(
        AgentType.BIOINFORMATICS,
        MessageRole.ASSISTANT,
        json.dumps({
            "findings": all_findings,
            "finding_records": final_result["finding_records"],
            "summary": summary,
        }, ensure_ascii=False)
    )

    gate_observations = final_result.setdefault("evidence_gate_findings", [])
    if status_was_unclean:
        # Released at the ceiling. Recorded as an observation, not as a
        # forced release: `forced_release` is read one frame up as
        # `evidence_gate_degraded`, which withholds direction-coverage
        # eligibility from the round. The round already carries its unclean
        # status, which post-execution review reads directly, so the PI
        # learns this without that side effect.
        gate_observations.append(_evidence_gate_record(
            gate="execution-revision-ceiling",
            rule_id="scai-native/execution-revision-ceiling",
            subject=revision_key,
            detail=(
                f"Execution ended as '{settlement_status}' after "
                f"{prior_attempts} plan revision(s) in this stage. The "
                "revision budget is spent; the round settles as degraded "
                "rather than re-planning the same failure again."
            ),
            severity="advise",
            rejection_count=prior_attempts,
            rejection_limit=MAX_EXECUTION_REVISION_ATTEMPTS,
        ))

    if not figure_contract.passed:
        # No longer a gate. Measured here because this audit runs after the
        # workflow-owned repair paths (deterministic baselines, the
        # supplementary pass) and therefore sees more than the executor's
        # own advisory did.
        gate_observations.append(_evidence_gate_record(
            gate="required-figure-observation",
            rule_id="scai-native/required-figure-observation",
            subject="required-publication-figures",
            detail=(
                "Required result figures were not complete when the round "
                "settled. They are unrendered, stale, or held back by "
                "review/layout gates, so the PI must decide whether to "
                "repair them, accept the result with a limitation, or drop "
                "the deliverable: "
                + json.dumps(
                    figure_contract.summary().get("missing", []),
                    ensure_ascii=False,
                )
            ),
            severity="advise",
        ))

    # One-shot: the recompute prompt has now been delivered and acted on.
    analysis_state.runtime_recompute_pending = False
    cache_invalidate(
        analysis_state, _execution_cache_key(analysis_state, planning_stage)
    )

    result_state = {
        **state,
        "analysis_state": analysis_state,
        "bioinformatics_result": final_result,
        "execution_revision_attempt_id": attempt_id or None,
        "execution_revision_budget_key": revision_key,
        "execution_revision_budget": (
            spent.to_dict() if spent is not None else budget.to_dict()
        ),
        "execution_revision_save_failed": False,
    }

    # Mandatory Stage 1 boundary capture.  Foundation sealing is retired: a
    # failed capture is recorded truthfully and never converts Stage 1
    # completion into a failed status or a plan-revision condition.
    if action == "stage1_complete":
        from ...workflow.adata_checkpoint_hooks import (
            capture_and_persist_boundary,
            clear_settlement_scope_callback,
        )
        from ...services.plan_scope import capture_accepted_foundation_inventory

        source_context = result.get("resolved_adata_source_context") or {}
        inventory_error = []
        clear_settlement = clear_settlement_scope_callback(
            analysis_state, result.get("executor_settlement_scope_id")
        )

        def settle_stage1_checkpoint(outcome):
            changed = clear_settlement(outcome)
            if (
                int(analysis_state.current_round or 0) == 1
                and outcome.available
            ):
                try:
                    capture_accepted_foundation_inventory(
                        analysis_state,
                        analysis_state.current_plan,
                        outcome.record,
                        provenance="captured",
                    )
                    changed = True
                except Exception as exc:
                    inventory_error.append(str(exc)[:500])
                    logger.warning(
                        "[%s] Round 1 foundation inventory capture failed: %s",
                        self.session_id,
                        exc,
                    )
            return changed

        capture_outcome = await capture_and_persist_boundary(
            self,
            analysis_state,
            boundary="stage1_complete",
            event_scope=f"plan:{analysis_state.current_plan.id}",
            round_number=int(analysis_state.current_round or 0),
            planning_stage="stage1",
            phase=analysis_state.analysis_phase.value,
            source_plan_id=analysis_state.current_plan.id,
            direction=analysis_state.current_round_direction or "",
            research_label="Round 1 Stage 1 accepted atlas",
            summary_at_capture=str(final_result.get("summary") or ""),
            outcome_at_capture=str(final_result.get("status") or "completed"),
            source_preparation_ids_at_capture=tuple(
                source_context.get("source_preparation_ids") or []
            ),
            active_source_preparation_id=source_context.get(
                "active_source_preparation_id"
            ),
            source_scope_id_at_capture=source_context.get("active_source_scope_id"),
            executor_settlement_scope_id_at_capture=result.get(
                "executor_settlement_scope_id"
            ),
            execution_ids_at_capture=tuple(
                final_result.get("evidence_execution_ids") or []
            ),
            attempt_execution_ids_at_capture=tuple(
                result.get("settlement_attempt_execution_ids") or []
            ),
            before_state_save=settle_stage1_checkpoint,
            executor_checkpoint_name=result.get("executor_checkpoint_name"),
            executor_checkpoint_names=result.get("executor_checkpoint_names"),
        )
        if not capture_outcome.available:
            notice = (
                "No clean Stage 1 AnnData checkpoint is currently available; "
                "Stage 2 must verify the available live AnnData binding before use."
            )
            result_state["adata_checkpoint_notice"] = notice
            try:
                await self._send_message("status", notice, AgentType.PI)
            except Exception:
                logger.warning("could not surface Stage 1 checkpoint disclosure")
        elif inventory_error:
            notice = (
                "The Stage 1 AnnData checkpoint was captured, but accepted foundation "
                "inventory could not be recorded. A later Innovation plan will require "
                "reconstruction from retained approved-plan and execution records. "
                + inventory_error[0]
            )
            result_state["foundation_inventory_notice"] = notice
            try:
                await self._send_message("status", notice, AgentType.PI)
            except Exception:
                logger.warning("could not surface foundation inventory disclosure")

    if action == "stage1_complete":
        # Stage transition: stage1 genuinely completed → set up for stage2.
        # Don't cache the stage1 result — stage2 re-enters this node and must
        # run fresh. Biochem/pathology/literature cache survives so stage2
        # reuses them.
        result_state["planning_stage"] = "stage2"
        result_state["plan_approved"] = False
        result_state["pi_instructions"] = _reset_pi_instructions_for_stage2(
            state.get("pi_instructions", {})
        )
        result_state["planning_context"] = {
            "stage1_summary": final_result.get("summary", ""),
            "stage1_findings": final_result.get("findings", []),
            "stage1_figures": final_result.get("figures", []),
            "stage1_steps_executed": final_result.get("steps_executed", 0),
        }
        analysis_state.current_plan = None
        cache_invalidate(analysis_state, AgentType.BIOINFORMATICS)
    else:  # "complete"
        cache_store(analysis_state, AgentType.BIOINFORMATICS, final_result)
        if planning_stage == "stage2":
            result_state["planning_stage"] = "full"
            result_state["planning_context"] = None  # Clear stage1 context after stage2 completes

    return result_state


async def run_bioinformatics_analysis(self, state):
    # A retry re-enters the node; the previous attempt's persistence failure
    # must not pin the routing decision before this run has made one.
    state["execution_revision_save_failed"] = False
    started = await start_bioinformatics_analysis(self, state)
    if "_continue" not in started:
        return started
    ctx = await prepare_bioinformatics_instruction(
        self, state, started["_continue"]
    )
    result = await execute_bioinformatics_analysis(self, ctx)
    if (
        ctx.get("execution_request_blocked")
        or ctx.get("execution_attempt_persistence_failed")
    ):
        # No executor result exists to summarize. In particular, an ambiguous
        # request is not retried and a persistence failure never reaches the
        # PI summary path.
        blocked = bool(ctx.get("execution_request_blocked"))
        return {
            **state,
            "analysis_state": ctx["analysis_state"],
            "bioinformatics_result": {
                **dict(result),
                "status": "failed",
                "next_action": "wait_for_input",
            },
            "plan_revision_needed": False,
            "should_continue": False,
            "failed_node": (
                "bioinformatics_request_unacknowledged"
                if blocked else "bioinformatics_attempt_persistence"
            ),
            "execution_revision_save_failed": bool(
                ctx.get("execution_attempt_persistence_failed")
                or state.get("execution_revision_save_failed")
            ),
        }
    tail_lock = getattr(self, "_pause_bioinformatics_tail_lock", None)
    if tail_lock is None:
        await collect_bioinformatics_results(self, ctx, result)
        return await finalize_bioinformatics_analysis(self, ctx, result)

    async with tail_lock:
        # pause() may have won the tail-lock race after the autonomous loop.
        # In that case remain parked until Resume rather than starting review.
        await self._pause_event.wait()
        self.bioinformatics_agent._pause_gate_deferred = True
        try:
            await collect_bioinformatics_results(self, ctx, result)
            return await finalize_bioinformatics_analysis(self, ctx, result)
        finally:
            self.bioinformatics_agent._pause_gate_deferred = False
