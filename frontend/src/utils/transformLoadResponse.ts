import { buildAnnotationDataFromState, type AnnotationData } from './annotationGate'
import type {
  SessionLoadResponse,
  AgentSettingsResponse,
  RawRoundResult,
  RawTreatmentGroup,
  RawDataFile,
  RawBiochemistryIndicator,
  RawPublicationFigure,
  RawPublicationTable,
  RawResearchMandate,
  RawEscalationRequest,
  RawBlockingReason,
  RawGateDecisionRecord,
  RawGateProtocol,
} from '../types'
import { TASK_STATUSES } from '../stores/appStore'
import type {
  Session,
  RoundResult,
  FigureReviewStatus,
  LlmFailureInfo,
  AgentModels,
  AgentPrompts,
  AgentServerConfig,
  AgentTemperatures,
  AgentType,
  AgentVisionSettings,
  GateTimingSource,
  IntegratedReportPublication,
} from '../stores/appStore'
import { resultIdentityKey } from './roundKey'
import { normalizePlanDeliverables } from '../stores/domain'
import { normalizeImageBase64 } from './image'
import { normalizeTrustedApiUrl } from './urlSafety'

function opt<K extends string, V>(key: K, value: V | null | undefined): Partial<Record<K, V>> {
  return value != null ? { [key]: value } as Partial<Record<K, V>> : {}
}

// Tri-state flag from the backend: only literal true/false are meaningful;
// anything else (null, missing, malformed) means "unknown", never a conclusion.
export function parseTriStateBoolean(value: unknown): boolean | null {
  return value === true ? true : value === false ? false : null
}

function hasInterventionTarget(
  value: unknown,
): value is Record<string, unknown> & { node_name: string; generation: number } {
  if (!value || typeof value !== 'object') return false
  const candidate = value as Record<string, unknown>
  return (
    typeof candidate.node_name === 'string' &&
    typeof candidate.generation === 'number'
  )
}

export function transformRoundResults(raw: (RawRoundResult | null)[] | undefined): RoundResult[] {
  return (raw || []).map((r): RoundResult | null => {
    if (!r) return null
    const round = r.round ?? 0
    const phase: RoundResult['phase'] = (
      r.phase === 'innovation' || r.phase === 'integration' || r.phase === 'exploration'
        ? r.phase
        : 'exploration'
    )
    const lineageId = r.lineage_id || 'main'
    const directionKey = r.direction_key || r.direction || ''
    return {
      round,
      summary: r.pi_summary || r.summary || '',
      ...(r.report_segment_id ? { reportSegmentId: r.report_segment_id } : {}),
      phase,
      pathologyFindings: Array.isArray(r.pathology_findings) ? r.pathology_findings : [],
      pathologyCoverage: Array.isArray(r.pathology_coverage) ? r.pathology_coverage : [],
      bioinformaticsFindings: Array.isArray(r.bioinformatics_findings) ? r.bioinformatics_findings : [],
      biochemistryFindings: Array.isArray(r.biochemistry_findings) ? r.biochemistry_findings : [],
      literatureFindings: Array.isArray(r.literature_findings) ? r.literature_findings : [],
      literatureSourceTypes: Array.isArray(r.literature_source_types) ? r.literature_source_types : [],
      crossModalCandidates: Array.isArray(r.cross_modal_candidates) ? r.cross_modal_candidates : [],
      integrationCandidates: Array.isArray(r.integration_candidates) ? r.integration_candidates : [],
      roundStatus: r.round_status || 'completed',
      evidenceStatus: r.evidence_status || 'empty',
      ...(r.direction_coverage_eligible != null
        ? { directionCoverageEligible: r.direction_coverage_eligible }
        : {}),
      ...(r.bioinformatics_evidence_verified != null
        ? { bioinformaticsEvidenceVerified: r.bioinformatics_evidence_verified }
        : {}),
      evidenceExecutionIds: Array.isArray(r.evidence_execution_ids) ? r.evidence_execution_ids : [],
      evidenceNotes: Array.isArray(r.evidence_notes) ? r.evidence_notes : [],
      evidenceGateFindings: Array.isArray(r.evidence_gate_findings) ? r.evidence_gate_findings : [],
      evidenceGateDegraded: r.evidence_gate_degraded === true,
      ...(r.wait_policy ? { waitPolicy: r.wait_policy } : {}),
      lineageId,
      ...(r.branch_id ? { branchId: r.branch_id } : {}),
      ...(r.branch_label ? { branchLabel: r.branch_label } : {}),
      ...(r.restored_from_snapshot_id
        ? { restoredFromSnapshotId: r.restored_from_snapshot_id }
        : {}),
      directionKey,
      resultIdentityKey: resultIdentityKey({
        result_identity_key: r.result_identity_key,
        lineageId,
        phase,
        round,
        directionKey,
      }),
      ...(r.integration_report_summary ? { integrationReportSummary: r.integration_report_summary } : {}),
    }
  }).filter((r): r is RoundResult => r !== null)
}

function transformIntegratedReportPublication(
  raw: NonNullable<SessionLoadResponse['integrated_report_state']>['published'],
): IntegratedReportPublication | undefined {
  if (!raw) return undefined
  return {
    generationId: raw.generation_id,
    publicationRevision: raw.publication_revision,
    lineageId: raw.lineage_id || 'main',
    markdown: raw.markdown,
    figureRefs: (raw.figure_refs || []).map(ref => ({
      number: ref.number,
      figureId: ref.figure_id,
      name: ref.name,
      description: ref.description || '',
      figureType: ref.figure_type || 'other',
      ...(ref.render_sha256 ? { renderSha256: ref.render_sha256 } : {}),
      ...(ref.pdf_sha256 ? { pdfSha256: ref.pdf_sha256 } : {}),
      ...(ref.logical_figure_id ? { logicalFigureId: ref.logical_figure_id } : {}),
      reviewStatus: (ref.review_status || 'pending') as FigureReviewStatus,
      reviewUnavailable: ref.review_unavailable ?? false,
      revisionCount: ref.revision_count ?? 0,
      ...(ref.round_number != null ? { roundNumber: ref.round_number } : {}),
      diagnostic: ref.diagnostic ?? false,
      isPublication: ref.is_publication ?? true,
      ...(ref.pi_report_note ? { piReportNote: ref.pi_report_note } : {}),
    })),
    reportingLimitations: raw.reporting_limitations || [],
    catalogFingerprint: raw.catalog_fingerprint,
    publishedAt: raw.published_at,
  }
}

function transformTreatmentGroups(raw: RawTreatmentGroup[] | undefined) {
  return (raw || []).map((g) => ({
    id: g.id, name: g.name, description: g.description || '',
    sampleCount: g.sampleCount ?? g.sample_count ?? 1, order: g.order ?? 0,
  }))
}

function transformDataFiles(raw: RawDataFile[] | undefined) {
  return (raw || []).map((f) => ({
    id: f.id, filename: f.filename, filePath: f.filePath ?? f.file_path ?? '',
    section: f.section, dataType: f.dataType ?? f.data_type ?? '',
    groupId: f.groupId ?? f.group_id, sampleNumber: f.sampleNumber ?? f.sample_number,
    description: f.description, timestamp: f.timestamp || '',
  }))
}

function transformBiochemistryIndicators(raw: RawBiochemistryIndicator[] | undefined) {
  return (raw || []).map((r) => ({
    id: r.id, indicator: r.indicator, value: r.value, unit: r.unit,
    origin: r.origin ?? 'unknown',
    referenceRange: r.referenceRange ?? r.reference_range,
    interpretation: r.interpretation,
    groupId: r.groupId ?? r.group_id, sampleNumber: r.sampleNumber ?? r.sample_number,
    sourceGroupLabel: r.sourceGroupLabel ?? r.source_group_label ?? undefined,
    provenanceNotes: r.provenanceNotes ?? r.provenance_notes ?? [],
  }))
}

/**
 * Gallery badge fields carried by the load payload
 * (backend AnalysisState._serialize_publication_figures) and by the
 * integrated_report message. Declared here rather than on RawPublicationFigure
 * because they are optional on every other producer of a raw figure.
 */
export type RawFigureBadges = {
  round?: number | null
  round_number?: number | null
  layout_blocking?: boolean | null
  layoutBlocking?: boolean | null
  diagnostic?: boolean | null
}

function transformPublicationFigures(raw: (RawPublicationFigure & RawFigureBadges)[] | undefined) {
  return (raw || []).map((f) => ({
    id: f.id,
    name: f.name,
    description: f.description,
    figureType: f.figure_type || f.figureType || '',
    pngPath: f.png_path || f.pngPath || '',
    pdfPath: f.pdf_path || f.pdfPath || '',
    pngBase64: normalizeImageBase64(f.png_base64)
      ?? normalizeImageBase64(f.pngBase64),
    reviewStatus: (f.review_status || f.reviewStatus || 'pending') as FigureReviewStatus,
    reviewUnavailable: f.review_unavailable ?? f.reviewUnavailable ?? false,
    piFeedback: f.pi_feedback || f.piFeedback,
    revisionCount: f.revision_count ?? f.revisionCount ?? 0,
    createdAt: f.created_at || f.createdAt || '',
    // Same mapping ResultsPanel applies to a live figure message: a reload must
    // rebuild the round / layout-defect / diagnostic badges, not drop them and
    // wait for an integrated_report replay that may have aged out of history.
    round: f.round ?? f.round_number ?? undefined,
    layoutBlocking: f.layout_blocking ?? f.layoutBlocking ?? false,
    diagnostic: f.diagnostic ?? false,
    planStepId: f.plan_step_id ?? f.planStepId ?? undefined,
    planId: f.plan_id ?? f.planId ?? undefined,
    planRequirementKey: f.plan_requirement_key ?? f.planRequirementKey ?? undefined,
    submittedPlanStepId: f.submitted_plan_step_id ?? f.submittedPlanStepId ?? undefined,
    supervisorBindingDecision: f.supervisor_binding_decision ?? f.supervisorBindingDecision ?? undefined,
    supervisorBindingReason: f.supervisor_binding_reason ?? f.supervisorBindingReason ?? undefined,
    sourceExecutionId: f.source_execution_id ?? f.sourceExecutionId ?? undefined,
    purpose: f.purpose ?? undefined,
    isPublication: f.is_publication ?? f.isPublication ?? true,
  }))
}

function transformPublicationTables(raw: RawPublicationTable[] | undefined) {
  return (raw || []).map((t) => ({
    id: t.id,
    name: t.name,
    description: t.description,
    csvPath: t.csv_path || t.csvPath || '',
    columns: Array.isArray(t.columns) ? t.columns : [],
    previewData: Array.isArray(t.preview_data) ? t.preview_data : (t.previewData || []),
    reviewStatus: (t.review_status || t.reviewStatus || 'pending') as FigureReviewStatus,
    piFeedback: t.pi_feedback || t.piFeedback,
    createdAt: t.created_at || t.createdAt || '',
  }))
}

function transformGraphicAbstract(raw: SessionLoadResponse['graphic_abstract']) {
  if (!raw) return undefined
  return {
    id: raw.id,
    prompt: raw.prompt || '',
    imageBase64: normalizeImageBase64(raw.image_base64)
      ?? normalizeImageBase64(raw.imageBase64),
    textDiagram: raw.text_diagram || raw.textDiagram || undefined,
    isTextMode: raw.is_text_mode ?? raw.isTextMode ?? false,
    createdAt: raw.created_at || raw.createdAt || '',
  }
}

export interface LiteratureConfigStoreUpdates {
  literatureMode?: string
  deepResearchModel?: string
  deepResearchLlmBaseUrl?: string
  deepResearchApiKey?: string
  googleApiKey?: string
  pubmedEmail?: string
  literatureMaxSearchRounds?: number
}

export type StoreUpdates = {
  stateVersion?: number
  roundWaitSeconds?: number
  independentReviewerEnabled?: boolean
  /** Rebuilt from the authoritative annotation_state; null when no gate pending. */
  annotationGateData?: AnnotationData | null
  /** Pending LLM/disabled-agent intervention rebuilt from authoritative state. */
  llmFailureInfo?: LlmFailureInfo | null
  runtimeRestoreStatus?: 'complete' | 'unavailable' | 'intentionally_kept'
  runtimeRestoreWarning?: string | null
  prompts?: AgentPrompts
  models?: AgentModels
  temperatures?: AgentTemperatures
  agentServerConfigs?: Partial<Record<AgentType, AgentServerConfig>>
  agentVisionSettings?: AgentVisionSettings
} & LiteratureConfigStoreUpdates

export interface TransformedLoadResponse {
  sessionUpdates: Partial<Session>
  storeUpdates: StoreUpdates
}

export function transformAgentSettings(data: AgentSettingsResponse): StoreUpdates {
  const agentServerConfigs = Object.fromEntries(
    Object.entries(data.agent_server_configs).map(([agent, config]) => [
      agent,
      {
        llmBaseUrl: config?.llm_base_url ?? '',
        apiKey: config?.api_key ?? '',
        ...(config?.fallback_base_url !== undefined ? { fallbackBaseUrl: config.fallback_base_url } : {}),
        ...(typeof config?.context_window === 'number'
          ? { contextWindow: config.context_window }
          : {}),
        ...(typeof config?.effective_context_window === 'number'
          ? { effectiveContextWindow: config.effective_context_window }
          : {}),
      },
    ]),
  ) as Partial<Record<AgentType, AgentServerConfig>>
  const literature = data.literature_config

  return {
    prompts: data.prompts,
    models: data.models,
    temperatures: data.temperatures,
    agentServerConfigs,
    agentVisionSettings: data.vision_settings,
    ...opt('literatureMode', literature.mode),
    ...opt('deepResearchModel', literature.deep_research_model),
    ...opt('deepResearchLlmBaseUrl', literature.deep_research_llm_base_url),
    ...opt('deepResearchApiKey', literature.deep_research_api_key),
    ...opt('googleApiKey', literature.google_api_key),
    ...opt('pubmedEmail', literature.pubmed_email),
    ...opt('literatureMaxSearchRounds', literature.max_search_rounds),
  }
}

export function transformResearchMandate(raw: RawResearchMandate) {
  return {
    version: raw.version,
    objectiveId: raw.objective_id,
    objective: raw.objective || '',
    constraints: raw.constraints || [],
    redLines: raw.red_lines || [],
    reservedDecisions: raw.reserved_decisions || [],
    autonomy: raw.autonomy || 'legacy',
    softEscalationTimeoutSeconds:
      raw.soft_escalation_timeout_seconds ?? -1,
    unattendedHardWaitSeconds:
      typeof raw.unattended_hard_wait_seconds === 'number'
        ? Number(raw.unattended_hard_wait_seconds)
        : null,
    budget: {
      maxAdditionalCycles: Number(
        (raw.budget as Record<string, unknown> | null | undefined)
          ?.max_additional_cycles ?? 3,
      ),
      maxDirectionRounds:
        typeof (raw.budget as Record<string, unknown> | null | undefined)
          ?.max_direction_rounds === 'number'
          ? Number((raw.budget as Record<string, unknown>).max_direction_rounds)
          : null,
      maxWallClockMinutes:
        typeof (raw.budget as Record<string, unknown> | null | undefined)
          ?.max_wall_clock_minutes === 'number'
          ? Number((raw.budget as Record<string, unknown>).max_wall_clock_minutes)
          : null,
    },
    cohortAuthorization: {
      allowedExcludedSamples:
        raw.cohort_authorization?.allowed_excluded_samples || [],
      allowedExcludedGroups:
        raw.cohort_authorization?.allowed_excluded_groups || [],
      allowedRegroupings:
        raw.cohort_authorization?.allowed_regroupings || [],
    },
    updatedAt: raw.updated_at || '',
  }
}

export function transformBatchSummary(raw: unknown): import('../stores/appStore').BatchSummary {
  const value = (raw && typeof raw === 'object' ? raw : {}) as Record<string, unknown>
  const declaration = value.declaration as Record<string, unknown> | null | undefined
  return {
    dispatchId: String(value.dispatch_id ?? ''),
    roundNumber: Number(value.round_number ?? 0),
    budgetScope: String(value.budget_scope ?? ''),
    stage: String(value.stage ?? ''),
    planId: String(value.plan_id ?? ''),
    planVersion: String(value.plan_version ?? ''),
    kind: String(value.kind ?? ''),
    origin: String(value.origin ?? ''),
    state: String(value.state ?? ''),
    resultStatus: (value.result_status as string | null | undefined) ?? null,
    reviewStatus: String(value.review_status ?? ''),
    reviewAction: (value.review_action as string | null | undefined) ?? null,
    reviewActor: (value.review_actor as string | null | undefined) ?? null,
    reviewContinuation: (value.review_continuation as string | null | undefined) ?? null,
    reviewReasoning: String(value.review_reasoning ?? ''),
    declaration: declaration ? {
      id: String(declaration.id ?? ''),
      planId: String(declaration.plan_id ?? ''),
      planVersion: String(declaration.plan_version ?? ''),
      scope: declaration.scope === 'subset' ? 'subset' : 'full',
      excludedSamples: Array.isArray(declaration.excluded_samples) ? declaration.excluded_samples.map(String) : [],
      excludedGroups: Array.isArray(declaration.excluded_groups) ? declaration.excluded_groups.map(String) : [],
      regrouping: (declaration.regrouping as string | null | undefined) ?? null,
      subsetRule: (declaration.subset_rule as string | null | undefined) ?? null,
      mandateVersion: (declaration.mandate_version as number | null | undefined) ?? null,
      acceptedBy: (declaration.accepted_by as string | null | undefined) ?? null,
      createdAt: declaration.created_at as string | undefined,
    } : null,
    additionalExecutionCyclesUsed: Number(value.additional_execution_cycles_used ?? 0),
    additionalExecutionCyclesLimit: Number(value.additional_execution_cycles_limit ?? 0),
    lineageId: String(value.lineage_id ?? 'main'),
  }
}

export function transformBatchReviewPublic(raw: unknown): import('../stores/appStore').BatchReviewPublic | null {
  const value = (raw && typeof raw === 'object' ? raw : null) as Record<string, unknown> | null
  if (!value) return null
  const question = (value.question && typeof value.question === 'object'
    ? value.question : {}) as Record<string, unknown>
  return {
    ready: Boolean(value.ready),
    escalationId: String(value.escalation_id ?? ''),
    gateInstanceId: (value.gate_instance_id as string | null | undefined) ?? null,
    dispatchId: String(value.dispatch_id ?? ''),
    reviewId: String(value.review_id ?? ''),
    roundNumber: Number(value.round_number ?? 0),
    stage: String(value.stage ?? ''),
    status: String(value.status ?? ''),
    questionRevision: Number(value.question_revision ?? 1),
    question: {
      text: String(question.text ?? ''),
      options: (Array.isArray(question.options) ? question.options : []).map((item) => {
        const option = item as Record<string, unknown>
        return {
          label: String(option.label ?? ''),
          description: String(option.description ?? ''),
          action: (option.action && typeof option.action === 'object'
            ? option.action : {}) as Record<string, unknown>,
        }
      }),
      recommended: (question.recommended as number | null | undefined) ?? null,
      whyAsking: String(question.why_asking ?? ''),
      impactIfWrong: String(question.impact_if_wrong ?? ''),
    },
    followupQuestion: (value.followup_question as string | null | undefined) ?? null,
    deadlineAt: (value.deadline_at as string | null | undefined) ?? null,
  }
}

export function transformMidBatchPublic(raw: unknown): import('../stores/appStore').MidBatchPublic | null {
  const value = (raw && typeof raw === 'object' ? raw : null) as Record<string, unknown> | null
  if (!value) return null
  const question = (value.question && typeof value.question === 'object'
    ? value.question : {}) as Record<string, unknown>
  return {
    ready: Boolean(value.ready),
    escalationId: String(value.escalation_id ?? ''),
    parkId: String(value.park_id ?? ''),
    dispatchId: String(value.dispatch_id ?? ''),
    roundNumber: Number(value.round_number ?? 0),
    stage: String(value.stage ?? ''),
    status: String(value.status ?? ''),
    parkStatus: String(value.park_status ?? ''),
    questionRevision: Number(value.question_revision ?? 1),
    questionDigest: String(value.question_digest ?? ''),
    question: {
      text: String(question.text ?? ''),
      options: (Array.isArray(question.options) ? question.options : []).map((item) => {
        const option = item as Record<string, unknown>
        return {
          label: String(option.label ?? ''),
          description: String(option.description ?? ''),
          action: (option.action && typeof option.action === 'object'
            ? option.action : {}) as Record<string, unknown>,
        }
      }),
      recommended: (question.recommended as number | null | undefined) ?? null,
      whyAsking: String(question.why_asking ?? ''),
      impactIfWrong: String(question.impact_if_wrong ?? ''),
    },
    followupQuestion: (value.followup_question as string | null | undefined) ?? null,
    deadlineAt: (value.deadline_at as string | null | undefined) ?? null,
  }
}

export function transformRoundLoopPublic(raw: unknown): import('../stores/appStore').RoundLoopPublic {
  const value = (raw && typeof raw === 'object' ? raw : {}) as Record<string, unknown>
  return {
    phase: String(value.phase ?? ''),
    pendingReviewDispatchId: (value.pending_review_dispatch_id as string | null | undefined) ?? null,
    pendingReviewStatus: (value.pending_review_status as string | null | undefined) ?? null,
    pendingReviewEscalationId: (value.pending_review_escalation_id as string | null | undefined) ?? null,
    additionalExecutionCyclesUsed: value.additional_execution_cycles_used == null ? null : Number(value.additional_execution_cycles_used),
    additionalExecutionCyclesLimit: value.additional_execution_cycles_limit == null ? null : Number(value.additional_execution_cycles_limit),
    budgetScope: (value.budget_scope as string | null | undefined) ?? null,
    wallClockExhausted: Boolean(value.wall_clock_exhausted),
    gateSupplementaryBlocked: Boolean(value.gate_supplementary_blocked),
    budgetBlockedCodes: Array.isArray(value.budget_blocked_codes)
      ? value.budget_blocked_codes.map(String)
      : [],
    currentPlanId: (value.current_plan_id as string | null | undefined) ?? null,
    currentPlanStage: (value.current_plan_stage as string | null | undefined) ?? null,
    currentPlanApprovedBy: (value.current_plan_approved_by as string | null | undefined) ?? null,
    userSummaryRequested: Boolean(value.user_summary_requested),
    pendingRevision: (value.pending_revision as Record<string, unknown> | null | undefined) ?? null,
    roundStopRecommendation: (value.round_stop_recommendation as Record<string, unknown> | null | undefined) ?? null,
    readOnly: Boolean(value.read_only),
    structuredNotice: (value.structured_notice as string | null | undefined) ?? null,
    batchSummaries: Array.isArray(value.batch_summaries)
      ? value.batch_summaries.map(transformBatchSummary)
      : [],
  }
}

export function transformBlockingReasons(raw?: RawBlockingReason[]) {
  return (raw ?? []).map(({ code, detail, requires_human }) => ({
    code, detail, requiresHuman: requires_human === true,
  }))
}

export function transformEscalation(raw: RawEscalationRequest) {
  return {
    id: raw.id,
    reasons: transformBlockingReasons(raw.reasons),
    pendingTextProposal: raw.pending_text_proposal ?? null,
    context: raw.context ?? 'gate',
    subcontext: String(raw.result_summary?.subcontext ?? ''),
    publicationReady: raw.result_summary?.phase === 'ready'
      && raw.result_summary?.ready_question_revision === (raw.question_revision || 1),
    gate: raw.gate ?? null,
    gateInstanceId: raw.gate_instance_id ?? null,
    dispatchId: raw.dispatch_id ?? null,
    reviewId: raw.review_id ?? null,
    roundNumber: raw.round_number || 0,
    stage: raw.stage || '',
    question: {
      text: raw.question?.text || '',
      options: (raw.question?.options || []).map(option => ({
        label: option.label,
        description: option.description || '',
        action: option.action || {},
      })),
      recommended: raw.question?.recommended ?? null,
      whyAsking: raw.question?.why_asking || '',
      impactIfWrong: raw.question?.impact_if_wrong || '',
    },
    hardTrigger: raw.hard_trigger ?? null,
    category: raw.category || 'judgement',
    citedRedLines: raw.cited_red_lines || [],
    status: raw.status,
    decisionId: raw.decision_id ?? null,
    answeredBy: raw.answered_by ?? null,
    freeTextFollowupCount: raw.free_text_followup_count || 0,
    followupQuestion: raw.followup_question ?? null,
    mode: raw.mode || 'legacy',
    mandateVersion: raw.mandate_version || 1,
    questionRevision: raw.question_revision || 1,
    softTimeoutSeconds: raw.soft_timeout_seconds ?? null,
    timeoutSource: raw.timeout_source === 'unattended' || raw.timeout_source === 'soft' || raw.timeout_source === 'round_wait'
      ? raw.timeout_source
      : null,
    timeoutSeconds: raw.timeout_seconds ?? null,
    capturedRoundWaitSeconds: raw.captured_round_wait_seconds ?? null,
    deadlineAt: raw.deadline_at ?? null,
    createdAt: raw.created_at || '',
  }
}

export function transformGateDecisionRecord(raw: RawGateDecisionRecord) {
  return {
    id: raw.id,
    gate: raw.gate,
    roundNumber: raw.round_number,
    stage: raw.stage || '',
    gateInstanceId: raw.gate_instance_id ?? null,
    actor: raw.actor,
    delegatedBy: raw.delegated_by ?? null,
    mode: raw.mode || 'legacy',
    action: raw.action || {},
    rationale: raw.rationale || '',
    claimIds: raw.claim_ids || [],
    escalationId: raw.escalation_id ?? null,
    mandateVersion: raw.mandate_version ?? null,
    snapshotId: raw.snapshot_id ?? null,
    createdAt: raw.created_at || '',
  }
}

/** Only the two published D1 causes suppress the clock; everything else is an
 * ordinary (possibly manual) wait with no extra explanation. */
export function normalizeTimingSource(value: unknown): GateTimingSource | null {
  return value === 'offline_expired' || value === 'unverifiable'
    ? value
    : null
}

export function transformGateProtocol(raw?: RawGateProtocol | null) {
  if (!raw) return undefined
  // The canonical answer receipt is projected as ``pending_answer`` on the
  // public protocol; it carries the identity of the presentation that was
  // answered. Map it once here so load, state sync, prepare and the answer
  // paths all produce the same protocol shape.
  const pending = raw.pending_answer && typeof raw.pending_answer === 'object'
    ? raw.pending_answer
    : null
  // §7.2.4: a retired supplementary request is a resume target of its own.
  // The load projection carries it beside the answer receipt, and dropping it
  // here is what made the page unable to start the one consumer that exists.
  const extended = raw as unknown as Record<string, unknown>
  const rawTarget = extended.resume_target as Record<string, unknown> | null | undefined
  return {
    reasons: transformBlockingReasons(raw.reasons),
    gate: raw.gate ?? pending?.gate ?? null,
    instanceId: raw.instance_id ?? pending?.instance_id ?? null,
    mode: raw.mode ?? null,
    ready: !!raw.ready,
    questionRevision: raw.question_revision ?? null,
    presentationRevision:
      raw.presentation_revision ?? pending?.presentation_revision ?? null,
    planId: raw.plan_id ?? null,
    waitSeconds: raw.wait_seconds ?? null,
    deadlineAt: raw.deadline_at ?? null,
    remainingSeconds: raw.remaining_seconds ?? null,
    timingSource: normalizeTimingSource(raw.timing_source),
    hardWait: !!raw.hard_wait,
    hardWaitReason: raw.hard_wait_reason ?? null,
    requiresExplicitUser: !!raw.requires_explicit_user,
    paused: !!raw.paused,
    presentationReady: !!raw.presentation_ready,
    originRequired: raw.origin_required !== false,
    triggerCode: raw.trigger_code ?? null,
    triggerDetail: raw.trigger_detail ?? null,
    triggerInputDigest: raw.trigger_input_digest ?? null,
    sampleConflicts: Array.isArray(raw.sample_conflicts)
      ? raw.sample_conflicts
      : null,
    answerState: raw.answer_state
      ?? (pending ? 'answer_received' : null),
    resumeRequired: raw.resume_required !== undefined
      ? !!raw.resume_required
      : Boolean(pending),
    clientRequestId:
      raw.client_request_id ?? pending?.client_request_id ?? null,
    lineageId: raw.lineage_id ?? pending?.lineage_id ?? null,
    stateVersion: typeof raw.state_version === 'number' ? raw.state_version : null,
    resumeReason: typeof extended.resume_reason === 'string'
      ? extended.resume_reason
      : null,
    resumeTarget: rawTarget
      && typeof rawTarget.kind === 'string'
      && typeof rawTarget.request_id === 'string'
      ? { kind: rawTarget.kind, request_id: rawTarget.request_id }
      : null,
    supplementaryRequestId: typeof extended.supplementary_request_id === 'string'
      ? extended.supplementary_request_id
      : null,
    supplementaryPhase: typeof extended.supplementary_phase === 'string'
      ? extended.supplementary_phase
      : null,
  }
}

export function transformLoadResponse(data: SessionLoadResponse): TransformedLoadResponse {
  const status: Session['status'] = TASK_STATUSES.includes(data.status as Session['status'])
    ? data.status as Session['status']
    : 'pending'

  const sessionUpdates: Partial<Session> = {
    ...opt('name', data.name),
    status,
    ...opt('currentRound', data.current_round),
    ...opt('instruction', data.initial_instruction),
    ...opt('treatmentGroups', data.treatment_groups != null ? transformTreatmentGroups(data.treatment_groups) : undefined),
    ...opt('dataFiles', data.data_files != null ? transformDataFiles(data.data_files) : undefined),
    ...opt('biochemistryIndicators', data.biochemistry_indicators != null ? transformBiochemistryIndicators(data.biochemistry_indicators) : undefined),
    ...opt('roundResults', data.round_results != null ? transformRoundResults(data.round_results) : undefined),
    ...opt('finalSummary', data.final_summary),
    ...opt('publicationFigures', data.publication_figures != null ? transformPublicationFigures(data.publication_figures) : undefined),
    ...opt('publicationTables', data.publication_tables != null ? transformPublicationTables(data.publication_tables) : undefined),
    ...opt('figureRevisionTasks', data.figure_revision_tasks != null ? data.figure_revision_tasks.map((task) => ({
      id: task.id,
      logicalFigureId: task.logical_figure_id,
      planId: task.plan_id ?? undefined,
      planRequirementKey: task.plan_requirement_key ?? undefined,
      currentFigureId: task.current_figure_id,
      sourceExecutionId: task.source_execution_id ?? undefined,
      status: task.status,
      reason: task.reason,
      mustFix: task.must_fix,
      suggestions: task.suggestions,
      attemptCount: task.attempt_count,
      maxAttempts: task.max_attempts,
      createdAt: task.created_at,
      updatedAt: task.updated_at,
    })) : undefined),
    ...opt('bulkInputProfiles', data.bulk_input_profiles != null ? data.bulk_input_profiles.map((profile) => ({
      id: profile.id,
      sourceFileId: profile.source_file_id,
      shape: profile.shape,
      annotationColumns: profile.annotation_columns,
      candidateSampleColumns: profile.candidate_sample_columns,
      numericFractionByColumn: profile.numeric_fraction_by_column,
      integerLikeFraction: profile.integer_like_fraction,
      negativeValueCount: profile.negative_value_count,
      missingValueSummary: profile.missing_value_summary,
      declaredScale: profile.declared_scale,
      profileStatus: profile.profile_status,
      complete: profile.complete,
      rowsScanned: profile.rows_scanned,
      errorCode: profile.error_code ?? undefined,
      createdAt: profile.created_at,
    })) : undefined),
    ...opt('methodDecisions', data.method_decisions != null ? data.method_decisions.map((decision) => ({
      id: decision.id,
      modality: decision.modality ?? 'bulk_rna_seq',
      ...opt('inputProfileId', decision.input_profile_id ?? undefined),
      ...opt('planStepId', decision.plan_step_id ?? undefined),
      claimLevel: decision.claim_level,
      decisionStatus: decision.decision_status ?? 'selected',
      method: decision.method,
      rationale: decision.rationale,
      diagnostics: decision.diagnostics ?? [],
      limitations: decision.limitations ?? '',
      executionId: decision.execution_id,
      decisionSource: decision.decision_source,
      ...opt('piConsultationId', decision.pi_consultation_id ?? undefined),
      roundNumber: decision.round_number,
      createdAt: decision.created_at,
    })) : undefined),
    ...opt('graphicAbstract', data.graphic_abstract != null ? transformGraphicAbstract(data.graphic_abstract) : undefined),
    ...opt(
      'integratedReportPublication',
      transformIntegratedReportPublication(data.integrated_report_state?.published),
    ),
    ...opt(
      'integratedReport',
      data.integrated_report_state?.published?.markdown
        ?? data.integrated_report
        ?? undefined,
    ),
    ...(data.exploration_report_url !== undefined
      ? { explorationReportUrl: normalizeTrustedApiUrl(data.exploration_report_url) ?? '' } : {}),
    ...opt(
      'integrationReportUrl',
      normalizeTrustedApiUrl(data.integration_report_url),
    ),
    ...opt('restoreBranchId', data.restore_branch_id ?? undefined),
    ...(data.pause_warning !== undefined ? { pauseWarning: data.pause_warning } : {}),
    ...opt(
      'runtimePersistence',
      data.runtime_persistence && typeof data.runtime_persistence === 'object'
        ? data.runtime_persistence
        : undefined,
    ),
    ...opt('analysisPhase', data.analysis_phase),
    ...opt('species', data.species),
    ...opt('speciesResolved', data.species_resolved),
    ...opt('speciesGenesValidated', data.species_genes_validated),
    ...(data.research_mandate
      ? { researchMandate: transformResearchMandate(data.research_mandate) }
      : {}),
    ...(Array.isArray(data.escalations)
      ? { escalations: data.escalations.map(transformEscalation) }
      : {}),
    ...(Array.isArray(data.gate_decision_records)
      ? {
          gateDecisionRecords: data.gate_decision_records.map(
            transformGateDecisionRecord,
          ),
        }
      : {}),
    ...(data.gate_protocol
      ? { gateProtocol: transformGateProtocol(data.gate_protocol) }
      : {}),
    ...opt('planFormat', data.plan_format),
    ...opt('planReadOnly', data.plan_read_only),
    ...(data.current_plan
      ? {
          currentPlan: {
            id: String(data.current_plan.id ?? ''),
            stage: String(data.current_plan.stage ?? ''),
            status: String(data.current_plan.status ?? ''),
            body: (data.current_plan.body as string | null | undefined) ?? null,
            changeExplanation: (
              data.current_plan.change_explanation as string | null | undefined
            ) ?? null,
            approvedBy: (
              data.current_plan.approved_by as string | null | undefined
            ) ?? null,
            cohortDeclarationId: (
              data.current_plan.cohort_declaration_id as string | null | undefined
            ) ?? null,
            deliverables: normalizePlanDeliverables(
              (data.current_plan as Record<string, unknown>).deliverables,
            ),
          },
        }
      : {}),
    ...(Array.isArray(data.plan_versions)
      ? {
          planVersions: data.plan_versions.map((raw) => {
            const value = raw as Record<string, unknown>
            return {
              id: String(value.id ?? ''),
              status: String(value.status ?? ''),
              stage: String(value.stage ?? ''),
              approvedBy: (value.approved_by as string | null | undefined) ?? null,
              revisionOf: (value.revision_of as string | null | undefined) ?? null,
              changeExplanation: (value.change_explanation as string | null | undefined) ?? null,
              overview: String(value.overview ?? ''),
              bodyLength: Number(value.body_length ?? 0),
              planFormat: value.plan_format as 'structured' | 'text' | undefined,
              createdAt: value.created_at as string | undefined,
              approvedAt: (value.approved_at as string | null | undefined) ?? null,
            }
          }),
        }
      : {}),
    ...(Array.isArray(data.batch_reviews)
      ? {
          batchReviews: data.batch_reviews.map((raw) => {
            const value = raw as Record<string, unknown>
            return {
              id: String(value.id ?? ''),
              reviewAttemptId: String(value.review_attempt_id ?? ''),
              dispatchId: String(value.dispatch_id ?? ''),
              roundNumber: Number(value.round_number ?? 0),
              planId: String(value.plan_id ?? ''),
              planVersion: String(value.plan_version ?? ''),
              actor: String(value.actor ?? ''),
              controlAction: String(value.control_action ?? ''),
              reasoning: String(value.reasoning ?? ''),
              requestedChanges: (value.requested_changes as string | null | undefined) ?? null,
              continuation: (value.continuation as string | null | undefined) ?? null,
              reviewStatus: String(value.review_status ?? ''),
              reviewAvailable: Boolean(value.review_available ?? true),
              lineageId: String(value.lineage_id ?? 'main'),
              createdAt: value.created_at as string | undefined,
            }
          }),
        }
      : {}),
    ...(Array.isArray(data.unified_review_history)
      ? {
          unifiedReviewHistory: data.unified_review_history.map((raw) => {
            const value = raw as Record<string, unknown>
            return {
              id: String(value.id ?? ''),
              reviewAttemptId: String(value.review_attempt_id ?? ''),
              dispatchId: String(value.dispatch_id ?? ''),
              roundNumber: Number(value.round_number ?? 0),
              planId: String(value.plan_id ?? ''),
              planVersion: String(value.plan_version ?? ''),
              actor: String(value.actor ?? ''),
              controlAction: String(value.control_action ?? ''),
              continuation: (value.continuation as string | null | undefined) ?? null,
              reasoning: String(value.reasoning ?? ''),
              requestedChanges: (value.requested_changes as string | null | undefined) ?? null,
              roundStatus: (value.round_status as string | null | undefined) ?? null,
              reviewStatus: String(value.review_status ?? ''),
              reviewAvailable: Boolean(value.review_available ?? true),
              lineageId: String(value.lineage_id ?? 'main'),
              createdAt: value.created_at as string | undefined,
              superseded: Boolean(value.superseded ?? false),
            }
          }),
        }
      : {}),
    ...(Array.isArray(data.cohort_declarations)
      ? {
          cohortDeclarations: data.cohort_declarations.map((raw) => {
            const value = raw as Record<string, unknown>
            return {
              id: String(value.id ?? ''),
              planId: String(value.plan_id ?? ''),
              planVersion: String(value.plan_version ?? ''),
              scope: (value.scope === 'subset' ? 'subset' : 'full') as 'full' | 'subset',
              excludedSamples: Array.isArray(value.excluded_samples) ? value.excluded_samples.map(String) : [],
              excludedGroups: Array.isArray(value.excluded_groups) ? value.excluded_groups.map(String) : [],
              regrouping: (value.regrouping as string | null | undefined) ?? null,
              subsetRule: (value.subset_rule as string | null | undefined) ?? null,
              mandateVersion: (value.mandate_version as number | null | undefined) ?? null,
              acceptedBy: (value.accepted_by as string | null | undefined) ?? null,
              labelsVerified: parseTriStateBoolean(value.labels_verified),
              labelsSourceChanged: parseTriStateBoolean(value.labels_source_changed),
              createdAt: value.created_at as string | undefined,
            }
          }),
        }
      : {}),
    ...(data.round_loop_public
      ? { roundLoopPublic: transformRoundLoopPublic(data.round_loop_public) }
      : {}),
    ...(Array.isArray(data.batch_summaries)
      ? { batchSummaries: data.batch_summaries.map(transformBatchSummary) }
      : {}),
    ...(data.batch_review_public !== undefined
      ? { batchReviewPublic: transformBatchReviewPublic(data.batch_review_public) }
      : {}),
    ...(data.mid_batch_public !== undefined
      ? { midBatchPublic: transformMidBatchPublic(data.mid_batch_public) }
      : {}),
  }

  const storeUpdates: TransformedLoadResponse['storeUpdates'] = {
    ...opt('stateVersion', data.state_version),
    ...opt('roundWaitSeconds', typeof data.round_wait_seconds === 'number' ? data.round_wait_seconds : undefined),
    ...opt(
      'independentReviewerEnabled',
      typeof data.independent_reviewer_enabled === 'boolean'
        ? data.independent_reviewer_enabled
        : undefined,
    ),
    annotationGateData: buildAnnotationDataFromState(data.annotation_state, {
      ...opt('annotation_report_url', data.annotation_report_url),
      ...opt('detailed_report_url', data.detailed_report_url),
    }),
    llmFailureInfo: null,
  }

  if (
    status === 'waiting_input' &&
    (data.wait_input_reason === 'llm_failure' || data.wait_input_reason === 'marker_db_missing') &&
    hasInterventionTarget(data.llm_failure_info)
  ) {
    const info = data.llm_failure_info
    storeUpdates.llmFailureInfo = {
      agent: typeof info.agent === 'string' ? info.agent : '',
      model: typeof info.model === 'string' ? info.model : '',
      llmServer: typeof info.llm_server === 'string' ? info.llm_server : '',
      error: typeof info.error === 'string' ? info.error : '',
      failureKind: typeof info.failure_kind === 'string' ? info.failure_kind : undefined,
      questionToken: typeof info.question_token === 'string' ? info.question_token : undefined,
      allowedActions: Array.isArray(info.allowed_actions)
        ? info.allowed_actions.filter((item: unknown): item is string => typeof item === 'string')
        : undefined,
      replanAvailable: typeof info.replan_available === 'boolean' ? info.replan_available : undefined,
      nodeName: info.node_name,
      generation: info.generation,
      waitSeconds: typeof info.wait_seconds === 'number' ? info.wait_seconds : undefined,
      reason: data.wait_input_reason,
    }
  } else if (
    status === 'waiting_input' &&
    data.wait_input_reason === 'agent_disabled' &&
    hasInterventionTarget(data.agent_disabled_info)
  ) {
    const info = data.agent_disabled_info
    const agent = typeof info.agent === 'string' ? info.agent : ''
    storeUpdates.llmFailureInfo = {
      agent,
      model: '',
      llmServer: '',
      error: `Agent "${agent}" is disabled but required by step "${info.node_name}".`,
      nodeName: info.node_name,
      generation: info.generation,
      reason: 'agent_disabled',
    }
  }

  if (
    data.runtime_restore_status === 'complete' ||
    data.runtime_restore_status === 'unavailable' ||
    data.runtime_restore_status === 'intentionally_kept'
  ) {
    storeUpdates.runtimeRestoreStatus = data.runtime_restore_status
  }
  if (data.runtime_restore_warning != null) {
    storeUpdates.runtimeRestoreWarning = data.runtime_restore_warning
  } else if (data.runtime_restore_status) {
    storeUpdates.runtimeRestoreWarning = null
  }

  if (data.literature_config && typeof data.literature_config === 'object') {
    const lc = data.literature_config as Record<string, unknown>
    Object.assign(storeUpdates, {
      ...opt('literatureMode', typeof lc.mode === 'string' ? lc.mode : undefined),
      ...opt('deepResearchModel', typeof lc.deep_research_model === 'string' ? lc.deep_research_model : undefined),
      ...opt('deepResearchLlmBaseUrl', typeof lc.deep_research_llm_base_url === 'string' ? lc.deep_research_llm_base_url : undefined),
      ...opt('deepResearchApiKey', typeof lc.deep_research_api_key === 'string' ? lc.deep_research_api_key : undefined),
      ...opt('googleApiKey', typeof lc.google_api_key === 'string' ? lc.google_api_key : undefined),
      ...opt('pubmedEmail', typeof lc.pubmed_email === 'string' ? lc.pubmed_email : undefined),
      ...opt('literatureMaxSearchRounds', typeof lc.max_search_rounds === 'number' ? lc.max_search_rounds : undefined),
    })
  }

  return { sessionUpdates, storeUpdates }
}
