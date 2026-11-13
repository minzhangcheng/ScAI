"""Invariant helpers for score and mechanism registration."""
from __future__ import annotations

from .executor_dispatch import ToolAction
from .shared import current_execution_identity_error


def bind_facade(facade) -> None:
    globals().update(
        {name: value for name, value in vars(facade).items() if not name.startswith("__")}
    )


def eligible_execution_ids(code_history, *, round_number: int, successful_executions):
    return {
        execution.id
        for execution in successful_executions(
            code_history, round_number=round_number
        )
    }


def mechanism_execution_id_error(programs, eligible_ids: set[str]) -> str | None:
    invalid_ids = sorted(
        {
            evidence_id
            for program in programs
            for evidence_id in program.evidence_execution_ids
            if evidence_id not in eligible_ids
        }
    )
    if not invalid_ids:
        return None
    return (
        "Mechanism programs cite failed, contradictory, or unknown execution IDs: "
        f"{invalid_ids}. Available IDs: {sorted(eligible_ids)[-20:]}"
    )


async def handle_register_method_decision(context, tool_call) -> ToolAction:
    """Persist an agent method decision without prescribing or judging it."""
    from ...models.schemas import AnalysisStep, MethodDecision

    state = context.state
    args = tool_call.arguments
    modality = str(args.get("modality") or "bulk_rna_seq").strip()
    profile_id = str(args.get("input_profile_id") or "").strip()
    profile = next((
        item for item in state.bulk_input_profiles if item.id == profile_id
    ), None)
    execution_id = str(args.get("execution_id") or "").strip()
    execution = next((
        item for item in context.agent.code_history if item.id == execution_id
    ), None)
    error = current_execution_identity_error(state, execution, executor_context=context)
    if not modality:
        error = error or "modality is required"
    elif modality == "bulk_rna_seq":
        if profile is None:
            error = "input_profile_id does not identify a current host profile"
        elif error is None and profile.id not in (execution.input_profile_ids or []):
            error = "execution_id is not bound to the selected host input profile"
    elif profile_id and profile is None:
        error = "input_profile_id does not identify a current host profile"

    raw_step_id = args.get("plan_step_id")
    plan_step_id = None
    if raw_step_id is not None and str(
        getattr(state, "plan_format", "structured")
    ) != "text":
        try:
            plan_step_id = int(raw_step_id)
        except (TypeError, ValueError):
            error = error or "plan_step_id must be a positive integer"
        else:
            if plan_step_id < 1:
                error = error or "plan_step_id must be a positive integer"
            elif state.current_plan is not None and not any(
                int(step.id) == plan_step_id for step in state.current_plan.steps
            ):
                error = error or "plan_step_id does not identify a current plan step"

    pi_consultation_id = str(args.get("pi_consultation_id") or "").strip() or None
    if pi_consultation_id is not None and not any(
        item.id == pi_consultation_id and item.step_type == "consult_pi"
        for item in context.analysis_log
    ):
        error = error or "pi_consultation_id does not identify a current PI consultation"

    rationale = str(args.get("rationale") or "").strip()
    method = str(args.get("method") or "").strip()
    claim_level = str(args.get("claim_level") or "").strip()
    decision_status = str(args.get("decision_status") or "selected").strip()
    diagnostics = [
        str(item).strip()[:1000]
        for item in (args.get("diagnostics") or [])
        if str(item).strip()
    ][:20]
    limitations = str(args.get("limitations") or "").strip()[:4000]
    if not method:
        error = error or "method is required"
    elif claim_level not in {"inferential", "descriptive", "not_feasible"}:
        error = error or "claim_level is outside the closed vocabulary"
    elif decision_status not in {"selected", "not_selected", "inconclusive"}:
        error = error or "decision_status is outside the closed vocabulary"
    elif len(rationale) < 20:
        error = error or "rationale must explain the scientific choice"
    if error:
        context.messages.append({
            "role": "tool",
            "tool_call_id": tool_call.id,
            "content": f"register_method_decision rejected: {error}.",
        })
        return ToolAction.CONTINUE

    decision = MethodDecision(
        modality=modality,
        input_profile_id=profile.id if profile is not None else None,
        plan_step_id=plan_step_id,
        dispatch_id=getattr(context, "dispatch_id", None),
        claim_level=claim_level,
        decision_status=decision_status,
        method=method,
        rationale=rationale[:4000],
        diagnostics=diagnostics,
        limitations=limitations,
        execution_id=execution.id,
        decision_source=(
            "bioinformatics_with_pi_consultation"
            if pi_consultation_id is not None
            else "approved_plan_and_bioinformatics"
        ),
        pi_consultation_id=pi_consultation_id,
        round_number=state.current_round,
    )
    state.method_decisions.append(decision)
    context.messages.append({
        "role": "tool",
        "tool_call_id": tool_call.id,
        "content": (
            f"Method decision recorded: {decision.id}. Status: "
            f"{decision.decision_status}; claim level: {decision.claim_level}; "
            f"method: {decision.method}. This record is advisory provenance and "
            "does not control workflow progress."
        ),
    })
    context.analysis_log.append(AnalysisStep(
        step_number=context.step_count,
        step_type="register_method_decision",
        agent_reasoning=context.agent_reasoning,
        code_description=(
            f"Method decision {decision.id} ({decision.modality}, "
            f"{decision.decision_status}): {decision.method}"
        ),
    ))
    return ToolAction.CONTINUE


async def handle_register_publication_table(context, tool_call) -> ToolAction:
    """Register a CSV through host-owned path, digest, and lifecycle checks."""
    import csv
    import hashlib
    from pathlib import Path

    from ...models.schemas import (
        AnalysisStep, FigureReviewStatus, PublicationTable,
    )
    from ...services.cohort_identity import active_cohort_identity

    state = context.state
    args = tool_call.arguments
    workspace = Path(context.agent.sandbox.working_dir).resolve()
    raw_path = str(args.get("csv_path") or "").strip()
    candidate = Path(raw_path)
    if not candidate.is_absolute():
        candidate = workspace / candidate
    try:
        resolved = candidate.resolve(strict=True)
        relative = resolved.relative_to(workspace)
    except (OSError, ValueError):
        context.messages.append({
            "role": "tool",
            "tool_call_id": tool_call.id,
            "content": "register_publication_table rejected: csv_path must be an existing workspace file.",
        })
        return ToolAction.CONTINUE
    if candidate.is_symlink() or not resolved.is_file() or resolved.suffix.lower() != ".csv":
        context.messages.append({
            "role": "tool",
            "tool_call_id": tool_call.id,
            "content": "register_publication_table rejected: only regular, non-symlink CSV files are supported.",
        })
        return ToolAction.CONTINUE

    digest = hashlib.sha256()
    with resolved.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    try:
        with resolved.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            columns = [str(item)[:300] for item in (reader.fieldnames or [])][:200]
            preview = []
            total_rows = 0
            for row in reader:
                total_rows += 1
                if len(preview) < 10:
                    preview.append({
                        str(key)[:300]: str(value)[:2000]
                        for key, value in (row or {}).items()
                    })
    except (OSError, csv.Error, UnicodeError) as exc:
        context.messages.append({
            "role": "tool",
            "tool_call_id": tool_call.id,
            "content": f"register_publication_table rejected: CSV could not be read ({exc}).",
        })
        return ToolAction.CONTINUE

    active_lineage = getattr(state, "restore_branch_id", None) or "main"
    cohort = active_cohort_identity(state)
    source_id = str(args.get("evidence_execution_id") or "").strip()
    from .receipt_lookup import artifact_provenance, lookup_execution_receipt

    source = lookup_execution_receipt(
        state,
        source_id,
        current_receipts=getattr(context.agent, "code_history", None) or [],
    )
    source_error = current_execution_identity_error(state, source, executor_context=context)
    source_current = source_error is None
    approved_steps = {
        int(step.id) for step in (getattr(state.current_plan, "steps", None) or [])
    }
    candidate_steps = sorted({
        int(value) for value in (args.get("plan_step_ids") or [])
        if isinstance(value, int)
        and not isinstance(value, bool)
        and value in approved_steps
    })
    if (
        str(getattr(state, "plan_format", "structured")) == "text"
        or not source_current
        or getattr(context, "executor_run_kind", None) == "chat"
    ):
        candidate_steps = []
    _text_plan = str(getattr(state, "plan_format", "structured")) == "text"
    _provenance, _provenance_error = artifact_provenance(
        state,
        source_id or None,
        fallback_lineage=active_lineage,
        fallback_round=int(state.current_round or 0),
        fallback_plan_id=str(getattr(state.current_plan, "id", "") or "") or None,
        current_receipts=getattr(context.agent, "code_history", None) or [],
    )
    if _provenance_error:
        context.messages.append({
            "role": "tool",
            "tool_call_id": tool_call.id,
            "content": (
                "register_publication_table rejected: "
                f"{_provenance_error}."
            ),
        })
        return ToolAction.CONTINUE
    table = PublicationTable(
        name=str(args.get("name") or relative.stem)[:300],
        description=str(args.get("description") or "")[:4000],
        csv_path=str(resolved),
        csv_sha256=digest.hexdigest(),
        columns=columns,
        preview_data=preview,
        total_rows=total_rows,
        interpretation=str(args.get("interpretation") or "")[:4000] or None,
        review_status=FigureReviewStatus.APPROVED,
        lineage_id=_provenance["lineage_id"],
        plan_id=_provenance["plan_id"],
        dispatch_id=getattr(context, "dispatch_id", None),
        plan_step_ids=candidate_steps,
        plan_binding_status=(
            "bound" if _text_plan and source_current else
            "candidate" if candidate_steps else "unverified"
        ),
        plan_binding_reason=(
            "Current producer receipt and nominated plan step recorded for PI review."
            if candidate_steps else
            (
                f"No current eligible producer receipt was available: {source_error}."
                if source_error else
                "No candidate current-plan step was supplied."
            )
        ),
        round_number=_provenance["round_number"],
        analysis_generation=_provenance["analysis_generation"],
        cohort_generation=_provenance["cohort_generation"],
        cohort_digest=_provenance["cohort_digest"],
        source_execution_id=(
            source.id if source is not None else None
        ),
    )
    state.publication_tables.append(table)
    context.messages.append({
        "role": "tool",
        "tool_call_id": tool_call.id,
        "content": (
            f"Publication table registered: {table.id} ({relative.as_posix()}, "
            f"{table.total_rows} rows). Plan binding: {table.plan_binding_status}."
        ),
    })
    context.analysis_log.append(AnalysisStep(
        step_number=context.step_count,
        step_type="register_publication_table",
        agent_reasoning=context.agent_reasoning,
        code_description=f"Publication table {table.id}: {table.name}",
    ))
    return ToolAction.CONTINUE


async def handle_register_analysis_plan(context, tool_call) -> ToolAction:
    state = context.state
    messages = context.messages
    analysis_log = context.analysis_log
    step_count = context.step_count
    agent_reasoning = context.agent_reasoning
    args = tool_call.arguments
    from ...models.schemas import ScoringPlan
    from ...services.analysis_plan import (
        canonical_panel, panel_hash, summarize_edits,
        validate_edit_operations,
    )
    from ...services.gene_set_provenance import parse_provenance

    panel = canonical_panel(args.get("panel_genes"))
    if not panel:
        messages.append({
            "role": "tool",
            "tool_call_id": tool_call.id,
            "content": (
                "register_analysis_plan rejected: panel_genes is empty. "
                "Freeze the exact panel you intend to score."
            ),
        })
        return ToolAction.CONTINUE

    _prov, prov_error = parse_provenance(args.get("panel_source"))
    if prov_error:
        messages.append({
            "role": "tool",
            "tool_call_id": tool_call.id,
            "content": f"register_analysis_plan rejected: {prov_error}",
        })
        return ToolAction.CONTINUE

    edits, edit_error = validate_edit_operations(
        args.get("edit_operations")
    )
    if edit_error:
        messages.append({
            "role": "tool",
            "tool_call_id": tool_call.id,
            "content": f"register_analysis_plan rejected: {edit_error}",
        })
        return ToolAction.CONTINUE

    plan = ScoringPlan(
        score_name=args.get("score_name", ""),
        method=args.get("method", ""),
        hypothesis=args.get("hypothesis", ""),
        falsifier=args.get("falsifier", ""),
        panel_genes=panel,
        panel_hash=panel_hash(panel),
        panel_source=args.get("panel_source", ""),
        baseline_genes=canonical_panel(args.get("baseline_genes")),
        baseline_source=args.get("baseline_source", ""),
        edit_operations=edits,
        testing_family=[str(t) for t in (args.get("testing_family") or [])],
        registered_at_step=step_count,
        round_number=state.current_round,
        lineage_id=str(getattr(state, "restore_branch_id", None) or "main"),
        dispatch_id=getattr(context, "dispatch_id", None),
        analysis_plan_id=str(
            getattr(getattr(state, "current_plan", None), "id", "") or ""
        ),
    )
    state.scoring_plans.append(plan)

    plan_lines = [
        f"Plan frozen. plan_id={plan.id}. "
        f"Panel: {len(panel)} gene(s), hash {plan.panel_hash}. "
        f"Cite this plan_id when you call register_score."
    ]
    edit_summary = summarize_edits(edits)
    if edit_summary:
        plan_lines.append(edit_summary + ".")
    if not plan.falsifier:
        plan_lines.append(
            "No falsifier was stated. A score with no result that "
            "would count against it cannot support a conclusion "
            "either way."
        )
    if not plan.testing_family:
        plan_lines.append(
            "No testing_family was declared. If this panel goes into a "
            "shared enrichment call, its q-value depends on the other "
            "sets in that call and cannot be interpreted alone."
        )
    messages.append({
        "role": "tool",
        "tool_call_id": tool_call.id,
        "content": " ".join(plan_lines),
    })

    analysis_log.append(AnalysisStep(
        step_number=step_count, step_type="register_analysis_plan",
        agent_reasoning=agent_reasoning,
        code_description=(
            f"Plan {plan.id} for {plan.score_name}: "
            f"{len(panel)} genes via {plan.method}"
        ),
    ))

    return ToolAction.CONTINUE


def _reject_score_without_execution(messages, tool_call, execution_error):
    messages.append({
        "role": "tool",
        "tool_call_id": tool_call.id,
        "content": (
            "[REJECTED] register_score requires an exact successful "
            "execution_id from this ordinary text-plan run: "
            f"{execution_error}. No score was registered."
        ),
    })
    return ToolAction.CONTINUE


async def handle_register_score(context, tool_call) -> ToolAction:
    self = context.agent
    state = context.state
    messages = context.messages
    analysis_log = context.analysis_log
    step_count = context.step_count
    agent_reasoning = context.agent_reasoning
    args = tool_call.arguments
    from ...models.schemas import ScoreDefinition, ScoreDefinitionArtifactRef
    from ...services.analysis_plan import (
        describe_drift, diff_panels, panel_hash,
    )
    from ...services.gene_set_provenance import (
        assess_panel_power, parse_provenance, power_caveat,
    )
    from ...services.score_provenance import archive_score_definition

    score_execution_id = str(args.get("execution_id") or "").strip()
    execution = None
    if score_execution_id:
        candidates = [
            *(getattr(context.agent, "code_history", None) or []),
            *(getattr(state, "code_history", None) or []),
        ]
        execution = next(
            (
                item for item in candidates
                if str(getattr(item, "id", "") or "") == score_execution_id
            ),
            None,
        )
    execution_error = (
        current_execution_identity_error(
            state, execution, executor_context=context,
        )
        if score_execution_id else "execution_id is required"
    )
    ordinary_text_run = (
        str(getattr(state, "plan_format", "structured")) == "text"
        and str(getattr(context, "executor_run_kind", "ordinary") or "ordinary")
        == "ordinary"
    )
    if ordinary_text_run and execution_error:
        return _reject_score_without_execution(
            messages, tool_call, execution_error,
        )
    if execution is not None and not execution_error:
        execution_binding_status = "bound"
    elif score_execution_id:
        execution_binding_status = "invalid"
    else:
        execution_binding_status = "unbound"

    gene_list = args.get("gene_list") or []
    valid_definition_kinds = {
        "gene_panel", "gene_set_collection", "regulatory_network",
    }
    valid_artifact_roles = {
        "gene_set_membership", "regulatory_network",
        "ranked_input", "leading_edge",
    }
    requested_kind = str(args.get("definition_kind") or "").strip()
    if requested_kind in valid_definition_kinds:
        definition_kind = requested_kind
    elif not requested_kind and gene_list:
        # Compatibility for tool calls created before definition_kind became
        # required. New calls are constrained by the tool schema.
        definition_kind = "gene_panel"
    else:
        definition_kind = "unspecified"
    provenance, prov_error = parse_provenance(
        args.get("gene_list_source")
    )
    review_notes = []

    def record_review_observation(*, gate: str, rule_id: str, detail: str) -> None:
        record = _evidence_gate_record(
            gate=gate,
            rule_id=rule_id,
            detail=detail,
            subject=str(args.get("score_name", "") or ""),
            severity="advise",
        )
        record["round_number"] = state.current_round
        key = (record["gate"], record["rule_id"], record["subject"], record["round_number"])
        if not any(
            (
                existing.get("gate"),
                existing.get("rule_id"),
                existing.get("subject"),
                existing.get("round_number"),
            ) == key
            for existing in context.evidence_gate_findings
            if isinstance(existing, dict)
        ):
            context.evidence_gate_findings.append(record)

    raw_artifacts = args.get("definition_artifacts") or []
    definition_artifacts = []
    seen_artifacts = set()
    malformed_artifact = False
    for item in raw_artifacts[:8] if isinstance(raw_artifacts, list) else []:
        if isinstance(item, dict):
            role = str(item.get("role") or "").strip()
            table_id = str(item.get("table_id") or "").strip()
        else:
            role = str(getattr(item, "role", "") or "").strip()
            table_id = str(getattr(item, "table_id", "") or "").strip()
        if role not in valid_artifact_roles or not table_id:
            malformed_artifact = True
            continue
        key = (role, table_id)
        if key in seen_artifacts:
            continue
        seen_artifacts.add(key)
        definition_artifacts.append(ScoreDefinitionArtifactRef(
            role=role,
            table_id=table_id,
        ))

    active_lineage = getattr(state, "restore_branch_id", None) or "main"
    table_by_id = {
        str(getattr(table, "id", "") or ""): table
        for table in (getattr(state, "publication_tables", None) or [])
    }
    eligible_artifact_roles = set()
    unavailable_artifacts = []
    for reference in definition_artifacts:
        table = table_by_id.get(reference.table_id)
        eligible = bool(
            table is not None
            and str(getattr(table, "csv_sha256", "") or "").strip()
            and bool(getattr(table, "is_current", True))
            and str(getattr(table, "producer_status", "published")) == "published"
            and str(getattr(table, "lineage_id", "main") or "main") == active_lineage
        )
        if eligible:
            eligible_artifact_roles.add(reference.role)
        else:
            unavailable_artifacts.append(f"{reference.role}:{reference.table_id}")

    required_role = {
        "gene_set_collection": "gene_set_membership",
        "regulatory_network": "regulatory_network",
    }.get(definition_kind)
    if definition_kind == "gene_panel":
        definition_status = "complete" if gene_list else "incomplete"
    elif required_role:
        definition_status = (
            "complete" if required_role in eligible_artifact_roles else "incomplete"
        )
    else:
        definition_status = "incomplete"

    if definition_kind == "unspecified":
        detail = (
            f"definition_kind={requested_kind!r} is not supported."
            if requested_kind else
            "No definition_kind or flat gene panel was supplied."
        )
        review_notes.append(
            "Score definition kind is missing or invalid; the PI must treat the "
            "record as structurally incomplete."
        )
        record_review_observation(
            gate="register-score-definition",
            rule_id="score-definition-kind",
            detail=detail,
        )
    elif definition_kind == "gene_panel" and not gene_list:
        review_notes.append(
            "The gene_panel definition has no gene list; the PI must treat the "
            "record as structurally incomplete."
        )
        record_review_observation(
            gate="register-score-definition",
            rule_id="score-definition-artifact",
            detail="definition_kind=gene_panel requires a non-empty gene_list.",
        )
    elif required_role and required_role not in eligible_artifact_roles:
        review_notes.append(
            f"Definition artifact not registered: a current hash-bound "
            f"{required_role} table is required for {definition_kind}."
        )
        record_review_observation(
            gate="register-score-definition",
            rule_id="score-definition-artifact",
            detail=(
                f"definition_kind={definition_kind} requires an eligible "
                f"{required_role} publication table."
            ),
        )
    if malformed_artifact or unavailable_artifacts:
        detail_parts = []
        if malformed_artifact:
            detail_parts.append("Malformed definition artifact references were omitted.")
        if unavailable_artifacts:
            detail_parts.append(
                "Unavailable or ineligible references: "
                + ", ".join(unavailable_artifacts)
                + "."
            )
        review_notes.append(" ".join(detail_parts))
        record_review_observation(
            gate="register-score-definition",
            rule_id="score-definition-artifact-reference",
            detail=" ".join(detail_parts),
        )

    if prov_error:
        logger.warning(
            "[Bioinformatics] register_score provenance unresolved; "
            "recording a PI review observation"
        )
        provenance, _ = parse_provenance(
            "bespoke:valid provenance was not supplied; "
            "this score definition is unattributed and not reproducible"
        )
        review_notes.append(
            "Recorded without valid provenance; the PI must decide how much "
            "weight to give this unattributed definition."
        )
        record_review_observation(
            gate="register-score-provenance",
            rule_id="cite-the-resource-version",
            detail=str(prov_error),
        )

    # Link a flat panel to its frozen plan; structured definitions preserve
    # their membership or edge identity through registered table references.
    plan_id = str(args.get("plan_id", "") or "").strip()
    plan = next(
        (pl for pl in state.scoring_plans if pl.id == plan_id),
        None,
    )
    drift = {}
    panel_members = list(gene_list)
    if definition_kind == "gene_panel" and gene_list:
        if not plan_id or plan is None:
            known = ", ".join(
                pl.id for pl in state.scoring_plans[-5:]
            )
            detail = (
                "this score uses a gene panel, but no frozen plan_id was "
                "supplied. The record cannot establish that the panel was "
                "pre-specified before its result was visible."
                if not plan_id else
                f"no frozen plan with plan_id={plan_id!r}. "
                f"Recent plan_ids: {known or 'none'}."
            )
            logger.warning(
                "[Bioinformatics] register_score has no frozen plan; "
                "recording a PI review observation"
            )
            review_notes.append(
                "Recorded without a frozen plan; the panel was not pre-specified, "
                "so the PI must decide how this affects interpretation."
            )
            record_review_observation(
                gate="register-score-plan",
                rule_id="prespecify-the-family-before-results",
                detail=detail,
            )
            plan_id = ""
        else:
            drift = diff_panels(plan.panel_genes, gene_list)
            if plan.panel_genes:
                panel_members = list(plan.panel_genes)
    else:
        # Structured definitions still need an exact frozen plan when one is
        # supplied; complete membership artifacts alone are not preregistration.
        if (
            plan is None
            or not plan_id
            or str(getattr(plan, "score_name", "") or "")
            != str(args.get("score_name", "") or "")
            or str(getattr(plan, "method", "") or "")
            != str(args.get("method", "") or "")
        ):
            plan_id = ""

    n_matched = args.get("n_genes_matched")
    if definition_kind != "gene_panel":
        if n_matched is not None:
            review_notes.append(
                "n_genes_matched applies only to gene_panel; the supplied value "
                "was not used as a panel size or power input."
            )
            record_review_observation(
                gate="register-score-definition",
                rule_id="score-definition-matched-count",
                detail=(
                    "n_genes_matched applies only to gene_panel; do not use set, "
                    "regulator, edge, or ranked-input counts."
                ),
            )
        n_matched = None
        panel_members = []
        power = {}
    else:
        try:
            n_matched = int(n_matched) if n_matched is not None else None
        except (TypeError, ValueError):
            n_matched = None
        power = assess_panel_power(len(panel_members), n_matched)

    context.has_register_score = True
    score_def = ScoreDefinition(
        score_name=args.get("score_name", ""),
        method=args.get("method", ""),
        description=args.get("description", ""),
        parameters=args.get("parameters", {}),
        definition_kind=definition_kind,
        definition_status=definition_status,
        definition_artifacts=definition_artifacts,
        gene_list=gene_list,
        gene_list_source=args.get("gene_list_source", ""),
        background_source=str(args.get("background_source", "") or ""),
        provenance=provenance.to_dict(),
        n_genes=len(panel_members),
        n_genes_matched=n_matched,
        power=power,
        plan_id=plan_id,
        panel_hash=(panel_hash(panel_members) if definition_kind == "gene_panel" else ""),
        plan_drift=drift,
        round_number=state.current_round,
        execution_id=score_execution_id,
        analysis_plan_id=(
            str(getattr(execution, "plan_id", "") or "")
            if execution_binding_status == "bound" else ""
        ),
        dispatch_id=(
            getattr(execution, "dispatch_id", None)
            if execution_binding_status == "bound" else None
        ),
        lineage_id=(
            str(getattr(execution, "lineage_id", None) or "main")
            if execution_binding_status == "bound"
            else str(getattr(state, "restore_branch_id", None) or "main")
        ),
        analysis_generation=(
            int(getattr(execution, "analysis_generation", 0) or 0)
            if execution_binding_status == "bound" else 0
        ),
        cohort_generation=(
            int(getattr(execution, "cohort_generation", 0) or 0)
            if execution_binding_status == "bound" else 0
        ),
        cohort_digest=(
            getattr(execution, "cohort_digest", None)
            if execution_binding_status == "bound" else None
        ),
        execution_binding_status=execution_binding_status,
        is_current=True,
    )
    # Preserve the existing current-only replace-by-name contract, but archive
    # the exact replaced record so historical citations cannot silently
    # retarget a newer definition.
    existing_idx = next(
        (
            i for i, sd in enumerate(state.score_definitions)
            if sd.score_name == score_def.score_name
            and str(getattr(sd, "lineage_id", None) or "main")
            == str(getattr(state, "restore_branch_id", None) or "main")
        ),
        None
    )
    if existing_idx is not None:
        previous = state.score_definitions[existing_idx]
        previous.is_current = False
        previous.superseded_by_id = score_def.id
        previous.superseded_at = score_def.timestamp
        archive_score_definition(state, previous)
        state.score_definitions[existing_idx] = score_def
        await self._notify("status", f"Updated score: {score_def.score_name} ({score_def.method})")
    else:
        state.score_definitions.append(score_def)
        await self._notify("status", f"Registered score: {score_def.score_name} ({score_def.method})")

    action_word = "updated" if existing_idx is not None else "registered"
    result_lines = [
        f"Score '{score_def.score_name}' {action_word}. "
        f"Score definition ID: {score_def.id}. "
        f"Method: {score_def.method}. "
        f"Definition: {score_def.definition_kind} ({score_def.definition_status}). "
        f"Provenance: {provenance.citation()}. "
        f"This will appear in the report methodology."
    ]
    if provenance.is_bespoke:
        result_lines.append(
            "This definition source is recorded as hand-assembled. If a "
            "versioned database resource covers the same concept, prefer it: "
            "bespoke definitions are reported as such and carry less weight."
        )
    if n_matched is None and gene_list and definition_kind == "gene_panel":
        result_lines.append(
            "n_genes_matched was not supplied, so power was assessed on "
            "the nominal panel size. Report the number of panel genes "
            "actually present in the matrix for an accurate assessment."
        )
    if review_notes:
        # The observations must reach the report, not just the log.
        score_def.plan_drift = dict(score_def.plan_drift or {})
        score_def.plan_drift["pi_review_observations"] = list(review_notes)
    drift_text = describe_drift(drift) if drift else ""
    if drift_text:
        result_lines.append(
            f"NOTE: the scored panel departs from plan {plan_id}: "
            f"{drift_text}. This is recorded on the score and will "
            f"appear in the report. If the change was deliberate, say "
            f"why in the findings; if not, re-score the frozen panel. "
            + _method_rule_text("prespecify-the-family-before-results")
        )
    result_lines.extend(review_notes)
    caveat = power_caveat(power)
    if caveat:
        result_lines.append(caveat)
    messages.append({
        "role": "tool",
        "tool_call_id": tool_call.id,
        "content": " ".join(result_lines),
    })

    analysis_log.append(AnalysisStep(
        step_number=step_count, step_type="register_score",
        agent_reasoning=agent_reasoning,
        code_description=f"Score: {score_def.score_name} via {score_def.method}",
    ))

    return ToolAction.CONTINUE


async def handle_register_mechanisms(context, tool_call) -> ToolAction:
    self = context.agent
    state = context.state
    messages = context.messages
    analysis_log = context.analysis_log
    step_count = context.step_count
    agent_reasoning = context.agent_reasoning
    args = tool_call.arguments
    progs, err = validate_mechanism_program_payload(
        args,
        round_number=state.current_round,
        phase=str(getattr(state.analysis_phase, "value", state.analysis_phase)),
        stage=context.planning_stage,
        # The provenance of every registered score, so a claim
        # cannot be graded above what its instruments support.
        score_provenance={
            sd.score_name: (sd.provenance or {})
            for sd in state.score_definitions
            if getattr(sd, "score_name", "")
        },
    )
    if err:
        messages.append({
            "role": "tool",
            "tool_call_id": tool_call.id,
            "content": f"[REJECTED] {err} Please correct and call register_mechanism_programs again.",
        })
        analysis_log.append(AnalysisStep(
            step_number=step_count, step_type="register_mechanism_programs",
            agent_reasoning=agent_reasoning,
            findings=[], findings_summary=f"REJECTED: {err}",
        ))
        return ToolAction.CONTINUE
    eligible_ids = eligible_execution_ids(
        self.code_history,
        round_number=state.current_round,
        successful_executions=successful_evidence_executions,
    )
    err = mechanism_execution_id_error(progs, eligible_ids)
    if err:
        messages.append({
            "role": "tool",
            "tool_call_id": tool_call.id,
            "content": f"[REJECTED] {err}",
        })
        analysis_log.append(AnalysisStep(
            step_number=step_count,
            step_type="register_mechanism_programs",
            agent_reasoning=agent_reasoning,
            findings=[],
            findings_summary=f"REJECTED: {err}",
        ))
        return ToolAction.CONTINUE
    context.mechanism_programs_registered = True
    context.mechanism_programs.extend(progs)
    # Handler is the single writer to AnalysisState (see plan decision 1).
    state.data_driven_mechanism_programs.extend(progs)
    if progs:
        await self._notify("status", f"Registered {len(progs)} data-driven mechanism program(s)")
        content = (
            f"Registered {len(progs)} data-driven mechanism program(s). They will be "
            "reviewed by the PI, mapped against literature, and may appear as CANDIDATE "
            "mechanisms (not confirmed) in the report. You may now call report_findings."
        )
    else:
        await self._notify("status", "No data-driven mechanism program registered (reason recorded)")
        content = "Recorded that no data-driven mechanism program was registered. You may now call report_findings."
    messages.append({
        "role": "tool", "tool_call_id": tool_call.id, "content": content,
    })
    analysis_log.append(AnalysisStep(
        step_number=step_count, step_type="register_mechanism_programs",
        agent_reasoning=agent_reasoning,
        code_description=f"{len(progs)} mechanism program(s)",
    ))

    return ToolAction.CONTINUE
