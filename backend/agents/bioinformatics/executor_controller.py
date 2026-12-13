"""Public autonomous-executor controller."""
from __future__ import annotations

from . import (
    executor_collaboration,
    executor_auxiliary,
    executor_execute,
    executor_gene_sets,
    executor_loop,
    executor_plan,
    executor_registration,
    executor_report,
    executor_report_gates,
)

from ...services import plan_runtime


async def run_autonomous_analysis(
    agent,
    state,
    initial_instruction: str,
    max_steps: int = 200,
    figure_review_callback=None,
    supervisor_callback=None,
    resume_from_checkpoint: bool = True,
    planning_stage="full",
    adata_source=None,
    run_scope_id=None,
    settlement_scope_id=None,
    run_kind=None,
    supplementary_request_id=None,
    plan_doc_key=None,
    *,
    bindings,
):
    effective_run_kind = str(run_kind or "ordinary")
    if effective_run_kind == "figure_followup":
        raise ValueError(
            "Figure follow-up executor runs were retired in 0.69.2 and cannot be resumed"
        )
    if plan_doc_key and effective_run_kind not in executor_plan.SIDE_PLAN_STAGES:
        raise ValueError(
            "plan_doc_key is only valid for Chat and supplementary executor runs"
        )
    executor_loop.bind_facade(bindings.facade)
    executor_collaboration.bind_facade(bindings.facade)
    executor_auxiliary.bind_facade(bindings.facade)
    executor_execute.bind_facade(bindings.facade)
    executor_gene_sets.bind_facade(bindings.facade)
    executor_registration.bind_facade(bindings.facade)
    executor_report.bind_facade(bindings.facade)
    executor_report_gates.bind_facade(bindings.facade)
    executor_plan.reset_plan_run_state(agent)
    context = None
    try:
        context = await executor_loop.prepare_loop_context(
            agent, state, initial_instruction,
            max_steps=max_steps,
            figure_review_callback=figure_review_callback,
            supervisor_callback=supervisor_callback,
            resume_from_checkpoint=resume_from_checkpoint,
            planning_stage=planning_stage,
            adata_source=adata_source,
            run_scope_id=run_scope_id,
            settlement_scope_id=settlement_scope_id,
            run_kind=run_kind,
            supplementary_request_id=supplementary_request_id,
            plan_doc_key=plan_doc_key,
        )
        return await executor_loop.run_turn_loop(context)
    except Exception as exc:
        # Source preparation is operation-local: surface it as a bounded
        # plan-revision signal, never as a global execute refusal.
        from backend.services.adata_checkpoints.errors import (
            AdataSourcePreparationError,
        )

        if not isinstance(exc, AdataSourcePreparationError):
            raise
        effective_kind = effective_run_kind
        request_record = {}
        plan = (
            None
            if effective_kind in {"supplementary", "chat"}
            else plan_runtime.execution_plan(state)
        )
        if effective_kind == "supplementary":
            request_record = dict(
                ((getattr(state, "sandbox_state", None) or {}).get(
                    "supplementary_requests_v1"
                ) or {}).get(str(supplementary_request_id or ""))
                or {}
            )
        resolved_run_scope = str(
            request_record.get("executor_run_scope_id")
            or request_record.get("request_scope_id")
            or getattr(plan, "bioinformatics_run_scope_id", None)
            or run_scope_id
            or ""
        ) or None
        resolved_settlement_scope = str(
            request_record.get("executor_settlement_scope_id")
            or request_record.get("request_scope_id")
            or getattr(plan, "bioinformatics_settlement_scope_id", None)
            or settlement_scope_id
            or ""
        ) or None
        source_context = dict(
            (getattr(state, "sandbox_state", None) or {}).get(
                "resolved_adata_source_context_v1"
            )
            or {}
        )
        checkpoint_name = getattr(
            getattr(agent, "sandbox", None),
            "active_executor_checkpoint_name",
            None,
        )
        error_context = {}
        try:
            to_context = getattr(exc, "to_context", None)
            if callable(to_context):
                candidate = to_context()
                if isinstance(candidate, dict):
                    error_context = dict(candidate)
                    nested = error_context.get("context")
                    if isinstance(nested, dict):
                        error_context = {**error_context, **nested}
        except Exception:
            error_context = {}
        failed_source = (
            error_context.get("failed_source")
            or error_context.get("selection_error")
            or error_context.get("active_adata_var")
            or error_context.get("binding_name")
            or error_context.get("requested_checkpoint_id")
            or error_context.get("preparation_id")
            or str(exc)
        )
        available_sources = (
            error_context.get("available_sources")
            or error_context.get("candidate_names")
            or error_context.get("available_variables")
            or []
        )
        if isinstance(available_sources, str):
            available_sources = [available_sources]
        return {
            "status": "adata_source_error",
            "error": str(exc),
            "failed_source": str(failed_source),
            "available_sources": [
                str(item) for item in available_sources if str(item)
            ],
            "failure_category": "adata_source_preparation",
            "next_action": "plan_revision",
            "findings": [],
            "figures": [],
            "mechanism_programs": [],
            "code_history": [],
            "analysis_log": [],
            "steps_executed": 0,
            "evidence_execution_ids": [],
            "evidence_verified": None,
            "evidence_gate_degraded": False,
            "evidence_gate_findings": [],
            "executor_run_kind": effective_kind,
            "executor_run_scope_id": resolved_run_scope,
            "executor_settlement_scope_id": resolved_settlement_scope,
            "supplementary_request_id": supplementary_request_id,
            "attempt_execution_ids": [],
            "settlement_attempt_execution_ids": list(
                (getattr(state, "bioinformatics_settlement_attempt_ids", None) or {})
                .get(resolved_settlement_scope, [])
                if resolved_settlement_scope else []
            ),
            "resolved_adata_source_context": source_context,
            "executor_checkpoint_name": checkpoint_name,
            "plan_revision_needed": True,
            "plan_revision_context": {
                "technical_invariant": "adata_source_preparation",
                "adata_source_error": error_context,
            },
        }
