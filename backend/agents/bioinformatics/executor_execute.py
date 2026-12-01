"""Pure response assembly for the execute-code tool family."""
from __future__ import annotations

import ast
import uuid

from .executor_dispatch import ToolAction
from ...services.working_memory import (
    ProbeOutcome,
    build_probe_spec,
    compute_kernel_diff,
    known_execution_warnings,
    managed_names_for,
    probe_kernel,
    record_execution_lineage,
)
from ...utils.expression_contract_parts import expression_representation_mutators


MAX_IDENTICAL_SUCCESSFUL_EXECUTIONS = 3


def bind_facade(facade) -> None:
    globals().update(
        {name: value for name, value in vars(facade).items() if not name.startswith("__")}
    )


def build_execution_tool_result(code_execution, result) -> str:
    warnings = list(getattr(code_execution, "technical_warnings", None) or [])
    prefix = ""
    if warnings:
        prefix = (
            "Known technical warnings:\n"
            + "\n".join(f"- {warning}" for warning in warnings[:3])
            + "\n"
        )
    content = (
        prefix
        + f"Execution {'successful' if not result.error else 'failed'}.\n"
        f"Evidence execution ID: {code_execution.id}\n"
        f"Plan binding: {code_execution.plan_binding_status}"
        + (
            f" (plan {code_execution.plan_id}, steps {code_execution.plan_step_ids})\n"
            if code_execution.plan_binding_status in {"candidate", "confirmed", "bound"}
            else "\n"
        )
    )
    if code_execution.plan_binding_reason:
        content += f"Plan-link note: {code_execution.plan_binding_reason}\n"
    if code_execution.cohort_digest:
        content += (
            "Cohort identity: generation "
            f"{code_execution.cohort_generation}, "
            f"digest {code_execution.cohort_digest[:12]}...\n"
        )
    if result.output:
        content += f"Output:\n{result.output}\n"
    if result.error:
        content += f"Error: {result.error}\n"
        if "ModuleNotFoundError" in result.error:
            content += (
                "\nHint: A required package is not installed. "
                "Report the missing dependency, explain which analysis step is limited, "
                "and use an already-installed alternative only when the substitution is "
                "scientifically valid.\n"
            )
    if result.figures:
        content += f"Generated {len(result.figures)} figure(s).\n"
    return content


def _normalized_execution_code(code: str) -> str:
    """Normalize formatting noise for the bounded identical-cell guard."""
    return "\n".join(line.rstrip() for line in code.strip().splitlines())


def _execution_request_error(state, args, code_history) -> tuple[str, str | None]:
    """Validate objective execute-code input and its per-plan replay ceiling.

    This deliberately does not judge whether an analysis is scientifically useful.
    It only rejects a missing/no-op cell or a byte-equivalent cell that already
    succeeded three times under the same approved plan. Repeating work intentionally
    remains possible by expressing the new operation in a distinct cell.
    """
    code = args.get("code")
    if not isinstance(code, str) or not code.strip():
        return "", (
            "InvalidToolArgumentsError: execute_code requires a non-empty string "
            "in the 'code' field"
        )
    try:
        if not ast.parse(code).body:
            return code, (
                "InvalidToolArgumentsError: execute_code requires at least one "
                "executable Python statement"
            )
    except SyntaxError:
        # Preserve the existing execution/error path, which returns the concrete
        # Python syntax diagnostic to the agent.
        pass

    normalized = _normalized_execution_code(code)
    current_plan_id = str(
        getattr(getattr(state, "current_plan", None), "id", "") or ""
    ).strip() or None
    current_round = int(getattr(state, "current_round", 0) or 0)
    current_lineage = getattr(state, "restore_branch_id", None) or "main"
    sandbox_state = getattr(state, "sandbox_state", None) or {}
    current_analysis_generation = int(
        sandbox_state.get("analysis_generation", 0) or 0
    )
    cohort = sandbox_state.get("cohort_identity_v1") or {}
    current_cohort_digest = str(cohort.get("cohort_digest") or "") or None
    current_cohort_generation = int(cohort.get("cohort_generation", 0) or 0)
    prior_ids: list[str] = []
    for execution in code_history:
        execution_plan_id = str(
            getattr(execution, "plan_id", "") or ""
        ).strip() or None
        if execution_plan_id != current_plan_id:
            continue
        if int(getattr(execution, "round_number", 0) or 0) != current_round:
            continue
        if (getattr(execution, "lineage_id", None) or "main") != current_lineage:
            continue
        if int(
            getattr(execution, "analysis_generation", 0) or 0
        ) != current_analysis_generation:
            continue
        if int(
            getattr(execution, "cohort_generation", 0) or 0
        ) != current_cohort_generation:
            continue
        if current_cohort_digest is not None and str(
            getattr(execution, "cohort_digest", "") or ""
        ) != current_cohort_digest:
            continue
        status = str(getattr(execution, "execution_status", "") or "")
        succeeded = status == "succeeded" or (
            not status and not getattr(execution, "error", None)
        )
        if not succeeded:
            continue
        prior_code = getattr(execution, "code", "")
        if (
            isinstance(prior_code, str)
            and _normalized_execution_code(prior_code) == normalized
        ):
            prior_ids.append(str(getattr(execution, "id", "") or "unknown"))

    if len(prior_ids) >= MAX_IDENTICAL_SUCCESSFUL_EXECUTIONS:
        examples = ", ".join(prior_ids[-MAX_IDENTICAL_SUCCESSFUL_EXECUTIONS:])
        return code, (
            "RepeatedExecutionError: this identical code cell already succeeded "
            f"{len(prior_ids)} times under the current approved plan "
            f"(recent execution IDs: {examples}). Re-execution is blocked because "
            "the bounded identical-cell replay ceiling has been reached. Use the "
            "Supervisor/PI feedback to change the code or approach, move to another "
            "plan step, or call report_findings with the results already obtained."
        )
    return code, None


async def _reject_execution_request(context, tool_call, code: str, error: str) -> None:
    """Record a malformed/replayed tool request without creating a receipt."""
    logger.warning("[Bioinformatics] Blocking execute_code request: %s", error)
    await context.agent._notify("error", error)
    context.messages.append({
        "role": "tool",
        "tool_call_id": tool_call.id,
        "content": f"Execution blocked: {error}",
    })
    context.analysis_log.append(AnalysisStep(
        step_number=context.step_count,
        step_type="execute_code",
        agent_reasoning=context.agent_reasoning,
        code=code,
        code_error=error,
        code_description=str(tool_call.arguments.get("description") or ""),
        code_step_type=str(tool_call.arguments.get("step_type") or "technical"),
    ))
    context.consecutive_errors += 1
    context.total_errors += 1


def execution_plan_binding(
    state, args,
) -> tuple[str, list[int], str, str | None]:
    """Normalize an agent nomination without blocking scientific execution.

    The nomination is retained as execution context for the PI's completion
    decision. Invalid or missing IDs do not receive a technical plan link.
    """
    raw_purpose = str(args.get("execution_purpose") or "").strip().lower()
    purpose = raw_purpose or "unspecified"
    warnings: list[str] = []
    if purpose not in {"planned", "supplementary", "repair", "unspecified"}:
        warnings.append(
            "execution_purpose was not recognized and was recorded as unspecified"
        )
        purpose = "unspecified"
    raw_ids = args.get("plan_step_ids")
    if raw_ids is None:
        raw_ids = []
    elif not isinstance(raw_ids, list):
        warnings.append("plan_step_ids was not an array and was ignored")
        raw_ids = []
    step_ids: list[int] = []
    for value in raw_ids:
        if isinstance(value, bool):
            warnings.append("a non-integer plan_step_id was ignored")
            continue
        try:
            step_id = int(value)
        except (TypeError, ValueError):
            warnings.append("a non-integer plan_step_id was ignored")
            continue
        if step_id <= 0:
            warnings.append("a non-positive plan_step_id was ignored")
            continue
        if step_id not in step_ids:
            step_ids.append(step_id)

    plan = getattr(state, "current_plan", None)
    approved_ids = {
        int(step.id) for step in (getattr(plan, "steps", None) or [])
    }
    invalid = sorted(set(step_ids) - approved_ids)
    if invalid:
        warnings.append(
            f"unknown plan_step_ids {invalid} were ignored"
        )
        step_ids = [step_id for step_id in step_ids if step_id in approved_ids]
    has_plan = bool(str(getattr(plan, "id", "") or "").strip())
    if purpose in {"planned", "repair"}:
        if has_plan and step_ids:
            status = "candidate"
        else:
            status = "unverified"
            warnings.append(
                "planned work had no valid current-plan step nomination; PI review "
                "will determine its scientific relationship to the plan"
            )
    elif purpose == "supplementary":
        status = "supplementary"
        if step_ids:
            warnings.append(
                "supplementary execution cannot claim plan credit; nominated "
                "step IDs remain audit context only"
            )
    else:
        status = "candidate" if has_plan and step_ids else "unverified"
        warnings.append(
            "execution_purpose was omitted; valid current-plan step nominations "
            "were preserved as candidates for PI review"
            if status == "candidate"
            else "execution_purpose was omitted and no valid current-plan step "
                 "nomination was available"
        )
    return purpose, step_ids, status, "; ".join(dict.fromkeys(warnings)) or None


def execution_input_binding(state, args):
    """Normalize plan/profile candidates without refusing executable code."""
    purpose, step_ids, binding_status, warning = execution_plan_binding(
        state, args
    )
    raw_profile_ids = args.get("input_profile_ids")
    profile_ids = []
    if raw_profile_ids is None:
        raw_profile_ids = []
    elif not isinstance(raw_profile_ids, list):
        warning = warning or "input_profile_ids was not an array and was ignored"
        raw_profile_ids = []
    if isinstance(raw_profile_ids, list):
        proposed_ids = list(dict.fromkeys(
            str(value).strip() for value in raw_profile_ids if str(value).strip()
        ))
        known_ids = {item.id for item in state.bulk_input_profiles}
        profile_ids = [value for value in proposed_ids if value in known_ids]
        invalid_ids = sorted(set(proposed_ids) - known_ids)
        if invalid_ids:
            note = f"unknown input_profile_ids {invalid_ids} were ignored"
            warning = f"{warning}; {note}" if warning else note
    return purpose, step_ids, profile_ids, binding_status, warning


def _adata_source_provenance(state, executor_context=None):
    """Return Host-stamped source pointers for one execution receipt."""
    plan = (
        None if getattr(executor_context, "executor_run_kind", None) == "chat"
        else getattr(state, "current_plan", None)
    )
    resolved = dict(
        getattr(executor_context, "resolved_adata_source_context", None) or {}
    )
    preparation_id = str(resolved.get("preparation_id") or "").strip() or None
    if not preparation_id and executor_context is None:
        preparation_id = str(
            getattr(plan, "adata_source_preparation_id", "") or ""
        ).strip() or None
    preparation = None
    for record in getattr(state, "adata_source_preparations", None) or []:
        if str(getattr(record, "preparation_id", "")) == str(preparation_id):
            preparation = record
            break
    selection = getattr(executor_context, "adata_source", None)
    if selection is None:
        selection = getattr(plan, "adata_source", None)
    return {
        "adata_source_preparation_id": preparation_id,
        "adata_requested_checkpoint_id": (
            getattr(selection, "checkpoint_id", None)
            if getattr(selection, "mode", "current") in {
                "checkpoint_copy", "checkpoint_branch"
            }
            else None
        ),
        "adata_loaded_checkpoint_id": getattr(
            preparation, "loaded_checkpoint_id", None
        ),
        "adata_input_binding_id": getattr(preparation, "binding_id", None),
        "adata_input_binding_status": getattr(
            preparation, "binding_identity_status", None
        ),
        "adata_input_lineage_id": getattr(preparation, "adata_lineage_id", None),
        "adata_ancestor_checkpoint_id": getattr(
            preparation, "ancestor_checkpoint_id", None
        ),
    }


def _apply_registry_reconciliation_to_state(state, payload):
    """Sync Host records with the trusted kernel registry classification."""
    if not isinstance(payload, dict) or not payload.get("ok"):
        return False
    prep_statuses = payload.get("preparation_statuses") or {}
    binding_statuses = payload.get("binding_statuses") or {}
    changed = False
    canonical_status = str(payload.get("canonical_status") or "")
    if canonical_status in {"evolved", "missing"}:
        if getattr(state, "active_adata_checkpoint_id", None) is not None:
            state.active_adata_checkpoint_id = None
            changed = True
        if getattr(state, "active_adata_lineage_id", None) is not None:
            state.active_adata_lineage_id = None
            changed = True
    for record in getattr(state, "adata_source_preparations", None) or []:
        status = prep_statuses.get(str(getattr(record, "preparation_id", "")))
        if status:
            status = str(status)
            if record.binding_identity_status != status:
                record.binding_identity_status = status
                changed = True
            if str(status) in {"evolved", "missing"}:
                for field in ("anchor_name", "binding_id", "adata_lineage_id"):
                    if getattr(record, field, None) is not None:
                        setattr(record, field, None)
                        changed = True
    for record in getattr(state, "adata_live_bindings", None) or []:
        status = binding_statuses.get(str(getattr(record, "binding_id", "")))
        if status:
            status = str(status)
            if record.status != status:
                record.status = status
                changed = True
            # Status controls eligibility; retain the persisted anchor identity
            # even after the trusted kernel releases the live anchor.
    return bool(payload.get("changed")) or changed


def _design_observations(state, before_probe, after_probe):
    from ...services.working_memory.design import compute_design_observation

    try:
        return compute_design_observation(
            getattr(state, "design_maps", None) or [],
            before_probe,
            after_probe,
            state=state,
        )
    except Exception:
        logger.warning(
            "[Bioinformatics] Could not compute design observations",
            exc_info=True,
        )
        return []


def _resolved_input_binding_name(state, executor_context=None):
    """Return the plan's resolved working binding name, if any."""
    planning = getattr(state, "current_plan", None)
    preparation_id = str(
        (getattr(executor_context, "resolved_adata_source_context", None) or {}).get(
            "preparation_id"
        )
        or (
            getattr(planning, "adata_source_preparation_id", "")
            if executor_context is None
            else ""
        )
        or ""
    ).strip()
    if not preparation_id:
        return None
    for record in getattr(state, "adata_source_preparations", None) or []:
        if str(getattr(record, "preparation_id", "")) != preparation_id:
            continue
        mode = str(getattr(getattr(record, "selection", None), "mode", "current"))
        name = str(getattr(record, "binding_name", "") or "").strip()
        if (
            getattr(record, "binding_identity_status", "unknown") == "exact"
            and mode in {"checkpoint_copy", "live_binding", "promote_live"}
            and name
        ):
            return name if name != "adata" else None
    return None


async def record_active_adata_var(agent, state, context, name) -> bool:
    """Record one agent-declared working object after exact kernel validation."""
    if not await agent.is_live_adata(name):
        return False
    resolved = context.resolved_adata_source_context
    if resolved.get("active_adata_var") != name:
        for key in ("adata_var", "var", "cluster_key", "partition_digest", "selection_error"):
            resolved.pop(key, None)
    resolved["active_adata_var"] = name
    sandbox_state = dict(state.sandbox_state or {})
    sandbox_state["resolved_adata_source_context_v1"] = dict(resolved)
    state.sandbox_state = sandbox_state
    return True


def build_code_execution_receipt(
    state, code, result, execution_time, purpose, step_ids, cohort, profile_ids,
    binding_status, binding_reason, persistent_outputs, executor_context=None,
    input_cohort=None, execution_id=None, kernel_diff=None, technical_warnings=None,
    design_observations=None,
):
    """Build the schema-v2 receipt from host-observed execution facts."""
    source = _adata_source_provenance(state, executor_context)
    run_kind = getattr(executor_context, "executor_run_kind", None)
    supplementary = run_kind in {"supplementary", "chat"}
    code_execution = CodeExecution(
        code=code,
        output=result.output,
        error=result.error,
        figures=result.figures,
        execution_time=execution_time,
        round_number=state.current_round,
        analysis_modalities=infer_execution_modalities(code),
        evidence_schema_version=2,
        plan_id=(
            None
            if supplementary
            else str(getattr(state.current_plan, "id", "") or "").strip() or None
        ),
        dispatch_id=getattr(executor_context, "dispatch_id", None),
        plan_step_ids=[] if supplementary else step_ids,
        execution_purpose="supplementary" if supplementary else purpose,
        plan_binding_status="supplementary" if supplementary else binding_status,
        plan_binding_reason=(
            ("Owned by the Chat request scope." if run_kind == "chat"
             else "Owned by the durable supplementary request.")
            if supplementary
            else binding_reason
        ),
        execution_status="failed" if result.error else "succeeded",
        lineage_id=getattr(state, "restore_branch_id", None) or "main",
        analysis_generation=int(
            (state.sandbox_state or {}).get("analysis_generation", 0) or 0
        ),
        cohort_generation=int(cohort.get("cohort_generation", 0) or 0),
        cohort_digest=str(cohort.get("cohort_digest") or "") or None,
        adata_source_preparation_id=source["adata_source_preparation_id"],
        adata_requested_checkpoint_id=source["adata_requested_checkpoint_id"],
        adata_loaded_checkpoint_id=source["adata_loaded_checkpoint_id"],
        adata_input_binding_id=source["adata_input_binding_id"],
        adata_input_binding_status=source["adata_input_binding_status"],
        adata_input_lineage_id=source["adata_input_lineage_id"],
        adata_ancestor_checkpoint_id=source["adata_ancestor_checkpoint_id"],
        adata_input_cohort_digest=(
            str((input_cohort or {}).get("binding_cohort_digest") or "") or None
        ),
        adata_input_cohort_binding_id=(
            str((input_cohort or {}).get("binding_name") or "") or None
        ),
        executor_run_kind=run_kind,
        executor_run_scope_id=getattr(executor_context, "executor_run_scope_id", None),
        executor_settlement_scope_id=getattr(
            executor_context, "executor_settlement_scope_id", None
        ),
        supplementary_request_id=getattr(
            executor_context, "supplementary_request_id", None
        ),
        input_profile_ids=profile_ids,
        declared_persistent_outputs=[
            str(name).strip()
            for name in (persistent_outputs or [])
            if str(name).strip().isidentifier()
        ],
        kernel_diff=kernel_diff,
        design_observations=list(design_observations or []),
        technical_warnings=list(technical_warnings or []),
        realized_persistent_outputs=(
            [
                str(name).strip()
                for name in (persistent_outputs or [])
                if str(name).strip().isidentifier()
            ]
            if not result.error else []
        ),
    )
    if execution_id:
        code_execution.id = str(execution_id)
    return code_execution


async def record_execution_result(
    context, code_exec, result, code, description, step_type, purpose, step_ids,
    figure_analysis_metadata=None,
):
    """Publish one execution receipt, log entry, result, and exploratory figures."""
    agent = context.agent
    agent.code_history.append(code_exec)
    agent.last_result = result
    saved_figures = []
    if result.output:
        saved_figures = [
            Path(path).name for path in re.findall(
                r'\[Auto-saved\] (?:JPG|PNG): (.+\.(?:jpe?g|png))', result.output,
            )
        ]
    if figure_analysis_metadata:
        from ...services.report.figure_methods import capture_figure_methods
        capture_figure_methods(
            code_exec, figure_analysis_metadata, saved_figures, agent.sandbox.working_dir,
        )
    context.analysis_log.append(AnalysisStep(
        step_number=context.step_count,
        step_type="execute_code",
        agent_reasoning=context.agent_reasoning,
        code=code,
        code_output=(result.output or "")[-3000:],
        code_error=compact_traceback(result.error, max_chars=3000) if result.error else None,
        code_description=description,
        code_step_type=step_type,
        plan_id=code_exec.plan_id,
        dispatch_id=code_exec.dispatch_id,
        plan_step_ids=list(code_exec.plan_step_ids or []),
        execution_purpose=code_exec.execution_purpose,
        execution_id=code_exec.id,
        saved_figure_filenames=saved_figures,
        technical_warnings=list(getattr(code_exec, "technical_warnings", None) or []),
        round_number=code_exec.round_number,
    ))
    if result.output:
        await agent._notify("result", result.output[:2000])
    for figure in result.figures:
        await agent._notify("figure", figure)
        context.all_figures.append(figure)
        context.step_figures.append(figure)


async def handle_execute_code(context, tool_call) -> ToolAction:
    self = context.agent
    state = context.state
    messages = context.messages
    analysis_log = context.analysis_log
    step_count = context.step_count
    agent_reasoning = context.agent_reasoning
    args = tool_call.arguments
    code, request_error = _execution_request_error(
        state, args, self.code_history
    )
    if request_error:
        await _reject_execution_request(
            context, tool_call, code, request_error
        )
        return ToolAction.CONTINUE
    context.has_substantive_work = True
    description = args.get("description", "")
    step_type = args.get("step_type", "technical")
    persistent_outputs = args.get("persistent_outputs", [])
    (
        execution_purpose,
        plan_step_ids,
        input_profile_ids,
        plan_binding_status,
        binding_warning,
    ) = (
        execution_input_binding(state, args)
    )
    is_safe, security_error = self._validate_code(code)
    if not is_safe:
        error_msg = f"Code validation failed: {security_error}"
        logger.warning(f"[Bioinformatics] {error_msg}")
        await self._notify("error", error_msg)
        messages.append({
            "role": "tool",
            "tool_call_id": tool_call.id,
            "content": f"Execution blocked: {error_msg}. Please rewrite the code without using dangerous operations."
        })
        analysis_log.append(AnalysisStep(
            step_number=step_count, step_type="execute_code",
            agent_reasoning=agent_reasoning,
            code=code, code_error=error_msg,
            code_description=description, code_step_type=step_type,
        ))
        return ToolAction.CONTINUE
    if (
        state.analysis_phase == AnalysisPhase.EXPLORATION
        and not context.annotation_completed
        and _CELL_TYPE_ASSIGN_RE.search(code)
    ):
        guard_msg = (
            "Manual assignment to cell-type-like adata.obs columns "
            "(cell_type, celltype, cluster_identity, cell_identity, cell_annotation, annotation) "
            "is not allowed before cell type annotations have been confirmed through "
            "the annotate_clusters workflow. Please call annotate_clusters first."
        )
        logger.warning(f"[Bioinformatics] Blocked manual cell-type-like assignment: annotation not confirmed")
        messages.append({
            "role": "tool",
            "tool_call_id": tool_call.id,
            "content": f"Execution blocked: {guard_msg}"
        })
        analysis_log.append(AnalysisStep(
            step_number=step_count, step_type="execute_code",
            agent_reasoning=agent_reasoning,
            code=code, code_error=guard_msg,
            code_description=description, code_step_type=step_type,
        ))
        return ToolAction.CONTINUE
    await self._notify("status", f"[{step_type.upper()}] {description}")
    await self._notify("code", code)
    instrumented_code, sensitive_call_count = (
        instrument_expression_contract_calls(code)
    )
    preinstall_expression_runtime = (
        has_direct_expression_contract_call(code)
    )
    guarded_code = (
        instrumented_code
        if (
            preinstall_expression_runtime
            or not sensitive_call_count
        )
        else (
            build_expression_runtime_code()
            + "\n"
            + instrumented_code
        )
    )
    figures_dir = Path(self.sandbox.working_dir) / "figures"
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    wrapped_code = _build_exec_autosave_wrapper(
        guarded_code, str(figures_dir), timestamp
    )
    input_binding_name = _resolved_input_binding_name(state, context)
    binding_cohort_before = None
    binding_cohort_after = None
    try:
        cohort_before = await probe_canonical_cohort(self.sandbox)
    except Exception as cohort_error:
        logger.warning(
            "[Bioinformatics] Could not inspect pre-execution cohort: %s",
            compact_traceback(str(cohort_error), max_chars=1000),
        )
        cohort_before = None
    if input_binding_name:
        try:
            binding_cohort_before = await probe_binding_cohort(
                self.sandbox, input_binding_name
            )
        except Exception as binding_error:
            logger.warning(
                "[Bioinformatics] Could not inspect working-binding cohort: %s",
                compact_traceback(str(binding_error), max_chars=1000),
            )
            binding_cohort_before = None
    derived_names = {
        str(record.name)
        for record in (getattr(state, "adata_live_bindings", None) or [])
        if getattr(record, "status", "") == "registered"
    }
    representation_will_change = mutates_expression_representation(
        code, derived_names=derived_names,
    )
    try:
        static_mutators = expression_representation_mutators(
            code, derived_names=derived_names, include_derived=True,
        )
    except Exception:
        static_mutators = []
    memory_spec = build_probe_spec(state, managed_names=managed_names_for(self.sandbox))
    before_probe = await probe_kernel(self.sandbox, memory_spec)
    # Representation changes retain prior artifacts; no file-stem snapshot is
    # needed because report/gallery eligibility is no longer revoked.
    preexisting_artifact_versions = {}
    execution_started = time.perf_counter()
    user_code_execution_started = False
    invalidated_count = 0
    staleness_note = ""
    execution_id = str(uuid.uuid4())
    attempt_ids = context.attempt_execution_ids
    if execution_id not in attempt_ids:
        attempt_ids.append(execution_id)
    context.pending_dispatch.clear()
    context.pending_dispatch.update({
        "execution_id": execution_id,
        "status": "pending_dispatch",
    })
    if callable(context.save_checkpoint):
        try:
            await context.save_checkpoint(
                f"step_{step_count}_pending_dispatch_{execution_id}"
            )
        except BaseException:
            context.pending_dispatch.clear()
            if execution_id in attempt_ids:
                attempt_ids.remove(execution_id)
            raise
    dispatch_completed = False
    dispatch_reached_kernel = False
    dispatch_error = None
    try:
        runtime_setup_result = None
        if preinstall_expression_runtime:
            runtime_setup_result = await self.sandbox.execute(
                build_expression_runtime_code(),
                skip_safety_check=True,
            )
        if (
            runtime_setup_result is not None
            and runtime_setup_result.error
        ):
            result = runtime_setup_result
        else:
            user_code_execution_started = True
            result = await self.sandbox.execute(
                wrapped_code,
                declared_outputs=list(persistent_outputs or []),
                track_globals=True,
                skip_safety_check=True,
            )
        dispatch_completed = True
    except BaseException as exc:
        dispatch_error = exc
    finally:
        dispatch_reached_kernel = bool(
            getattr(self.sandbox, "_last_execution_reached_kernel", False)
        )
        if not dispatch_reached_kernel and execution_id in attempt_ids:
            attempt_ids.remove(execution_id)
        context.pending_dispatch.clear()
        if dispatch_reached_kernel and not dispatch_completed:
            context.pending_dispatch.update({
                "execution_id": execution_id,
                "status": "dispatch_unknown",
            })
        if callable(context.save_checkpoint):
            try:
                await context.save_checkpoint(
                    f"step_{step_count}_dispatch_result_{execution_id}"
                )
            except BaseException:
                # The reached-kernel attempt stays recoverable in the older
                # pending checkpoint.  A post-dispatch persistence error must
                # never replace the original execution/cancellation error.
                logger.warning(
                    "[Bioinformatics] Could not persist dispatch result checkpoint",
                    exc_info=True,
                )
        execution_time = time.perf_counter() - execution_started
        try:
            (
                invalidated_count,
                _stale_stems,
                staleness_note,
            ) = record_executed_representation_change(
                state,
                code,
                self.sandbox.working_dir,
                preexisting_artifact_versions,
                execution_started=user_code_execution_started,
                representation_mutated=representation_will_change,
            )
        except Exception as provenance_error:
            logger.warning(
                "[Bioinformatics] Could not record expression "
                "representation invalidation: %s",
                compact_traceback(
                    str(provenance_error), max_chars=1000
                ),
            )
        if invalidated_count:
            logger.warning(
                "[Bioinformatics] Invalidated %d stale artifacts "
                "after expression representation change",
                invalidated_count,
            )
    if dispatch_reached_kernel:
        try:
            await self.sandbox.execute(
                "import anndata as _ad\n"
                "for _name, _obj in list(globals().items()):\n"
                "    if isinstance(_obj, _ad.AnnData):\n"
                "        _obj.obs_names_make_unique()\n"
                "        _obj.var_names_make_unique()\n"
                "del _ad\n", skip_safety_check=True
            )
        except BaseException:
            logger.warning(
                "[Bioinformatics] AnnData name cleanup failed after execution",
                exc_info=True,
            )
    # Reconcile after the user cell and the bounded AnnData-name cleanup.  The
    # cleanup is a separate Host cell, so use the dispatch flag captured above
    # when deciding whether the user's attempt reached the kernel.
    try:
        _reconcile = getattr(
            self.sandbox, "reconcile_adata_registry_after_execution", None
        )
        if dispatch_reached_kernel and callable(_reconcile):
            _registry_name = str(
                (dict(getattr(state, "sandbox_state", None) or {})).get(
                    "adata_binding_registry_name"
                )
                or getattr(self.sandbox, "adata_binding_registry_name", "")
                or ""
            )
            _reconciled = await _reconcile(registry_name=_registry_name or None)
            if _apply_registry_reconciliation_to_state(state, _reconciled):
                try:
                    self.sandbox._note_execution_effect(
                        mutates_namespace=True,
                        reached_kernel=True,
                    )
                except Exception:
                    pass
            _source_after = _adata_source_provenance(state, context)
            context.resolved_adata_source_context.update({
                "preparation_id": _source_after["adata_source_preparation_id"],
                "binding_id": _source_after["adata_input_binding_id"],
                "binding_identity_status": _source_after[
                    "adata_input_binding_status"
                ],
                "adata_lineage_id": _source_after["adata_input_lineage_id"],
                "loaded_checkpoint_id": _source_after[
                    "adata_loaded_checkpoint_id"
                ],
                "ancestor_checkpoint_id": _source_after[
                    "adata_ancestor_checkpoint_id"
                ],
            })
    except Exception:
        logger.debug("post-execution registry reconciliation failed", exc_info=True)
    if dispatch_reached_kernel:
        after_probe = await probe_kernel(self.sandbox, memory_spec)
    else:
        after_probe = ProbeOutcome("unknown", reason="execution did not reach the kernel")
    kernel_diff = compute_kernel_diff(before_probe, after_probe)
    if dispatch_error is not None:
        raise dispatch_error
    try:
        cohort_after = await probe_canonical_cohort(self.sandbox)
        cohort_identity = record_cohort_transition(
            state, cohort_before, cohort_after
        )
    except Exception as cohort_error:
        logger.warning(
            "[Bioinformatics] Could not record active cohort identity: %s",
            compact_traceback(str(cohort_error), max_chars=1000),
        )
        cohort_identity = active_cohort_identity(state)
    if input_binding_name:
        try:
            binding_cohort_after = await probe_binding_cohort(
                self.sandbox, input_binding_name
            )
        except Exception as binding_error:
            logger.warning(
                "[Bioinformatics] Could not inspect post-execution working-binding cohort: %s",
                compact_traceback(str(binding_error), max_chars=1000),
            )
            binding_cohort_after = None
    expression_contracts = parse_expression_contracts(result.output)
    if expression_contracts:
        record_expression_contract(state, expression_contracts)
    result.output = strip_expression_contract_markers(result.output)
    technical_warnings = known_execution_warnings(result.output)
    if result.output:
        result.output = truncate_for_llm(result.output)
    if result.error:
        result.error = compact_traceback(result.error, max_chars=3000)
    if staleness_note:
        if result.error:
            result.error = f"{result.error}\n{staleness_note}".strip()
        else:
            result.output = f"{result.output or ''}\n{staleness_note}".strip()
    code_exec = build_code_execution_receipt(
        state, code, result, execution_time, execution_purpose, plan_step_ids,
        cohort_identity, input_profile_ids, plan_binding_status,
        binding_warning, persistent_outputs, executor_context=context,
        input_cohort=binding_cohort_after or binding_cohort_before,
        execution_id=execution_id,
        kernel_diff=kernel_diff,
        technical_warnings=technical_warnings,
        design_observations=(
            _design_observations(state, before_probe, after_probe)
        ),
    )
    await record_execution_result(
        context, code_exec, result, code, description, step_type,
        execution_purpose, plan_step_ids,
        figure_analysis_metadata=args.get("figure_analysis_metadata"),
    )
    try:
        record_execution_lineage(
            state,
            code_exec,
            before_probe,
            after_probe,
            mutators=static_mutators,
            purpose_text=f"{execution_purpose}: {description}",
        )
    except Exception:
        logger.warning(
            "[Bioinformatics] Could not record kernel lineage", exc_info=True,
        )
    # Construct the result before appending declaration diagnostics. The code
    # result (success/stdout/execution id) is authoritative even when the
    # separate active-AnnData declaration is invalid.
    tool_result = build_execution_tool_result(code_exec, result)
    swallowed_type, swallowed_doc_hint = (
        await self._detect_and_lookup_swallowed_error(result, code)
    )
    if swallowed_type:
        code_exec.evidence_eligible = False
        code_exec.execution_status = "partial"
        code_exec.evidence_rejection_reason = (
            f"Swallowed technical error: {swallowed_type}"
        )
    if result.error:
        await self._notify("error", result.error)
        context.consecutive_errors += 1
        context.total_errors += 1
    else:
        context.consecutive_errors = 0
        self._force_skip_counter = 0
        self._force_skip_error_type = None
        declared_active = args.get("active_adata_var")
        if declared_active is None:
            code_exec.active_adata_var_validation = "not_declared"
            code_exec.active_adata_declaration_status = "not_declared"
        else:
            declared_name = str(declared_active).strip()
            code_exec.active_adata_var = declared_name
            code_exec.declared_active_adata_var = declared_name
            if await record_active_adata_var(
                self, state, context, declared_name
            ):
                code_exec.active_adata_var_validation = "valid"
                code_exec.active_adata_declaration_status = "valid"
            else:
                code_exec.active_adata_var_validation = "invalid"
                code_exec.active_adata_declaration_status = "invalid"
                reason = (
                    f"the declared variable {declared_name!r} is not a live "
                    "AnnData in the kernel"
                )
                code_exec.active_adata_var_validation_reason = reason
                code_exec.active_adata_declaration_error = reason
                # The cell itself succeeded. Report the declaration failure as
                # a separate diagnostic, retaining stdout and execution identity
                # already assembled above.
                tool_result += (
                    "\nActive AnnData declaration was not recorded: "
                    f"{reason}. The code execution above remains successful "
                    f"(execution ID {code_exec.id}); no receipt or stdout was "
                    "discarded.\n"
                    "Recovery suggestion: list the live AnnData objects with "
                    "list_adata_checkpoints (or inspect the working namespace), "
                    "then nominate an existing live AnnData variable on the next "
                    "execute_code call."
                )
        if (self._current_analysis_state
                and self._current_analysis_state.species
                and not self._current_analysis_state.species_genes_validated
                and self._current_analysis_state.current_round == 1):
            validated = await self._auto_validate_species_genes()
            if validated:
                self._current_analysis_state.species_genes_validated = True
        if self._current_analysis_state:
            sandbox_state = self._current_analysis_state.sandbox_state or {}
            # Advisory provenance only (spec 4.7): the append-only record of
            # what each cell said it produced. Nothing reads it to decide what
            # to persist.
            deps = sandbox_state.setdefault("runtime_dependencies_v2", [])
            for var_name in (persistent_outputs or []):
                _var_name = str(var_name).strip()
                if _var_name.isidentifier() and _var_name not in deps:
                    deps.append(_var_name)
            sandbox_state["runtime_revision"] = getattr(
                self.sandbox, "runtime_revision", 0
            )
            self._current_analysis_state.sandbox_state = sandbox_state
            self.sandbox.sync_runtime_persistence_state(
                self._current_analysis_state
            )
    if swallowed_type:
        tool_result += _build_swallowed_error_feedback(
            swallowed_type, swallowed_doc_hint
        )
    messages.append({
        "role": "tool",
        "tool_call_id": tool_call.id,
        "content": tool_result
    })
    if context.consecutive_errors >= context.max_consecutive_errors:
        if state.analysis_phase == AnalysisPhase.EXPLORATION and not context.annotation_completed:
            logger.warning(f"[Bioinformatics] {context.consecutive_errors} consecutive errors, redirecting to mandatory steps")
            messages.append({
                "role": "user",
                "content": (
                    "[System] Too many consecutive code execution errors. "
                    "However, mandatory steps are not yet complete. "
                    "Try a simpler approach: run sc.tl.rank_genes_groups(adata_hvg, 'leiden', method='wilcoxon') "
                    "then call annotate_clusters."
                )
            })
        else:
            logger.warning(f"[Bioinformatics] {context.consecutive_errors} consecutive code errors, last-chance attempt")
            messages.append({
                "role": "user",
                "content": (
                    "[System] You have had several consecutive code execution errors. "
                    "This is your last chance to fix the code. Take a completely different "
                    "approach: simplify the code, use a different library function, or "
                    "write a minimal version first. If this attempt also fails, you MUST "
                    "call report_findings with whatever results you have so far."
                )
            })
        context.consecutive_errors = 0  # Reset after circuit breaker triggers
    elif context.total_errors >= context.max_total_errors:
        logger.warning(f"[Bioinformatics] {context.total_errors} total errors reached hard limit, forcing report")
        messages.append({
            "role": "user",
            "content": (
                "[System] Too many code execution errors overall. "
                "Stop trying to fix the code. Report your findings so far "
                "using the report_findings tool and move on."
            )
        })
    return ToolAction.CONTINUE
