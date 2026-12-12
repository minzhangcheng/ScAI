"""Invariant helpers for score and mechanism registration."""
from __future__ import annotations

from typing import Any

from .executor_dispatch import ToolAction
from .shared import current_execution_identity_error


def _testing_family_terms(value: Any) -> list[str]:
    """Normalize a declared multiple-testing family into an ordered term list.

    Accepts a list/tuple of terms or one comma/newline separated string. The
    same value reaches this tool as JSON (list) or as a model-formatted string,
    so both must mean the same family; empty and non-text values mean none.
    """
    if isinstance(value, str):
        parts = [
            piece
            for line in value.replace("\r\n", "\n").replace("\r", "\n").split("\n")
            for piece in line.split(",")
        ]
    elif isinstance(value, (list, tuple)):
        parts = [str(item) for item in value]
    else:
        return []
    terms: list[str] = []
    seen: set[str] = set()
    for part in parts:
        term = str(part).strip()
        if not term or term in seen:
            continue
        seen.add(term)
        terms.append(term)
    return terms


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


async def handle_register_publication_table(context, tool_call) -> ToolAction:
    """Register a CSV through host-owned path, digest, and lifecycle checks."""
    import csv
    import hashlib
    from pathlib import Path

    from ...models.schemas import PublicationTable, FigureReviewStatus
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
        plan_step_ids=[],
        plan_binding_status="unverified",
        plan_binding_reason=(
            f"No current eligible producer receipt was available: {source_error}."
            if source_error else None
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
            f"{table.total_rows} rows)."
            + (
                f" Producer receipt: {source_error}."
                if source_error else ""
            )
        ),
    })
    context.analysis_log.append(AnalysisStep(
        step_number=context.step_count,
        step_type="register_publication_table",
        agent_reasoning=context.agent_reasoning,
        code_description=f"Publication table {table.id}: {table.name}",
    ))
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
    from ...services.analysis_plan import panel_hash
    from ...services.statistical_gate_vocabulary import (
        FAMILY_REQUIRED_KINDS, score_kind,
    )
    from ...services.gene_set_provenance import (
        assess_panel_power, parse_provenance, power_caveat,
    )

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

    # Record the panel as scored. The plan step this analysis belongs to is
    # where the panel and testing family are stated before computing; this
    # record only says what was actually computed.
    panel_members = list(gene_list)
    testing_family = _testing_family_terms(args.get("testing_family"))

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
        testing_family=testing_family,
        plan_id="",
        panel_hash=(panel_hash(panel_members) if definition_kind == "gene_panel" else ""),
        plan_drift={},
        round_number=state.current_round,
    )
    # Deduplicate: update existing score with same name, or append new
    existing_idx = next(
        (i for i, sd in enumerate(state.score_definitions) if sd.score_name == score_def.score_name),
        None
    )
    if existing_idx is not None:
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
    if testing_family:
        result_lines.append(
            "Recorded testing family: " + ", ".join(testing_family) + "."
        )
    elif score_kind(score_def) in FAMILY_REQUIRED_KINDS:
        result_lines.append(
            "No testing_family was declared. If this score came from a shared "
            "enrichment call, its q-value depends on the other sets in that call "
            "and cannot be interpreted alone."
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
