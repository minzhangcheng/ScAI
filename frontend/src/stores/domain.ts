// Domain types shared across the app, plus their defaults.
// Split out of frontend/src/stores/appStore.ts verbatim.



export type AgentType = 'pi' | 'pathology' | 'bioinformatics' | 'biochemistry' | 'literature' | 'painter' | 'supervisor' | 'technique'
export const TASK_STATUSES = ['pending', 'running', 'completed', 'failed', 'paused', 'stopped', 'waiting_input', 'waiting_annotation', 'waiting_plan_review', 'waiting_species_input', 'generating_report'] as const
export type TaskStatus = (typeof TASK_STATUSES)[number]
export type FigureReviewStatus = 'pending' | 'approved' | 'accepted_with_reservations' | 'revision_requested'


// Auth types
export interface AuthUser {
  id: string
  username: string
  email?: string
  role?: 'admin' | 'user'
  status?: 'active' | 'pending' | 'readonly' | 'deleting'
}

/** A report follow-up handoff waiting for the user to edit and send in Chat. */
export interface PendingChatFollowup {
  sessionId: string
  branchId: string
  followupId: string
  instruction: string
}


// eslint-disable-next-line @typescript-eslint/no-explicit-any
export type ContentBlock = Record<string, any>

export interface Message {
  id: string
  type: 'status' | 'message' | 'code' | 'result' | 'error' | 'figure' | 'step' | 'prompt' | 'response' | 'thinking' | 'tool_call' | 'output' | 'completed' | 'progress' | 'round_summary' | 'data_request' | 'human_input_received' | 'human_input_requested' | 'literature' | 'pi_question' | 'pi_response' | 'findings' | 'figure_review' | 'figure_approved' | 'figure_revision' | 'integrated_report' | 'graphic_abstract' | 'detailed_report' | 'state_sync' | 'parallel_errors' | 'chat_delegation' | 'chat_result' | 'chat_error' | 'supervisor_feedback' | 'supervisor_summary' | 'supervisor_checkpoint' | 'annotation_confirmation' | 'exploration_report' | 'exploration_failed' | 'direction_correlation' | 'plan_review' | 'plan_approved' | 'modality_warning' | 'report_blocked' | 'integration_gate' | 'integration_complete'
  agent?: AgentType
  content: string | ContentBlock
  timestamp: string
}

export interface AgentError {
  id: string
  agent: AgentType
  errorType: string
  message: string
  details?: string
  round: number
  timestamp: string
  resolved: boolean
}

export interface PublicationFigure {
  id: string
  name: string
  description: string
  figureType: string
  pngPath: string
  pdfPath: string
  pngBase64?: string
  reviewStatus: FigureReviewStatus
  /** A visual verdict could not be obtained; this is not an approval. */
  reviewUnavailable?: boolean
  piFeedback?: string
  revisionCount: number
  createdAt: string
  /** Round that produced the figure, when it could be attributed. */
  round?: number
  /** The renderer measured text drawn underneath another artist. */
  layoutBlocking?: boolean
  /** Platform-written validation output rather than a result. */
  diagnostic?: boolean
  /** Approved analysis-plan step that requested this figure, when applicable. */
  planStepId?: number
  /** Approved plan revision that owns the linked step, when recorded. */
  planId?: string
  planRequirementKey?: string
  submittedPlanStepId?: number
  supervisorBindingDecision?: 'accept' | 'rebind' | 'supplementary' | 'reject'
  supervisorBindingReason?: string
  sourceExecutionId?: string
  /** Figure role recorded by the producer (for example result or baseline). */
  purpose?: string
  /** True for a registered publication artifact; false for workspace-only context. */
  isPublication?: boolean
  /** Stable number and publication identity assigned by Integrated Report. */
  reportNumber?: number
  reportGenerationId?: string
  piReportNote?: string
}

export interface IntegratedReportFigureRef {
  number: number
  figureId: string
  name: string
  description: string
  figureType: string
  renderSha256?: string
  pdfSha256?: string
  logicalFigureId?: string
  reviewStatus: FigureReviewStatus
  reviewUnavailable: boolean
  revisionCount: number
  roundNumber?: number
  diagnostic: boolean
  isPublication: boolean
  piReportNote?: string
}

export interface IntegratedReportPublication {
  generationId: string
  publicationRevision: number
  lineageId: string
  markdown: string
  figureRefs: IntegratedReportFigureRef[]
  reportingLimitations: string[]
  catalogFingerprint: string
  publishedAt: string
}

export interface PublicationTable {
  id: string
  name: string
  description: string
  csvPath: string
  columns: string[]
  previewData: Record<string, any>[]
  reviewStatus: FigureReviewStatus
  piFeedback?: string
  createdAt: string
}

export interface FigureRevisionTask {
  id: string
  logicalFigureId: string
  planId?: string
  planRequirementKey?: string
  currentFigureId: string
  sourceExecutionId?: string
  status: 'pending' | 'in_progress' | 'resolved' | 'blocked' | 'abandoned' | 'exhausted_excluded'
  reason: 'visual_revision' | 'reanalysis_required' | 'revision_failed' | 'attempts_exhausted' | 'cohort_changed'
  mustFix: string[]
  suggestions: string[]
  attemptCount: number
  maxAttempts: number
  createdAt: string
  updatedAt: string
}

export interface BulkInputProfile {
  id: string
  sourceFileId: string
  shape: number[]
  annotationColumns: string[]
  candidateSampleColumns: string[]
  numericFractionByColumn: Record<string, number>
  integerLikeFraction: number
  negativeValueCount: number
  missingValueSummary: Record<string, number>
  declaredScale: 'counts' | 'normalized' | 'transformed' | 'unknown'
  profileStatus: 'complete' | 'sampled' | 'failed'
  complete: boolean
  rowsScanned: number
  errorCode?: string
  createdAt: string
}

export interface MethodDecision {
  id: string
  modality: string
  inputProfileId?: string
  planStepId?: number
  claimLevel: 'inferential' | 'descriptive' | 'not_feasible'
  decisionStatus: 'selected' | 'not_selected' | 'inconclusive'
  method: string
  rationale: string
  diagnostics: string[]
  limitations: string
  executionId: string
  decisionSource: 'approved_plan_and_bioinformatics' | 'bioinformatics_with_pi_consultation'
  piConsultationId?: string
  roundNumber: number
  createdAt: string
}

export interface GraphicAbstract {
  id: string
  prompt: string
  imageBase64?: string
  textDiagram?: string
  isTextMode?: boolean
  createdAt: string
}

export interface TreatmentGroup {
  id: string
  name: string
  description: string
  sampleCount: number
  order: number
}

export interface DataFile {
  id: string
  filename: string
  filePath: string
  section: 'pathology' | 'sequencing' | 'biochemistry'
  dataType: string
  groupId?: string
  sampleNumber?: number
  description?: string
  timestamp: string
}

export interface BiochemistryIndicator {
  id: string
  indicator: string
  value: number
  unit: string
  origin?: 'manual' | 'extracted' | 'unknown'
  referenceRange?: string
  interpretation?: string
  groupId?: string
  sampleNumber?: number
  sourceGroupLabel?: string
  provenanceNotes?: string[]
}

export interface RoundResult {
  reportSegmentId?: string
  round: number
  summary: string
  phase: 'exploration' | 'innovation' | 'integration' | ''
  pathologyFindings: string[]
  pathologyCoverage?: import('../types').PathologyCoverage[]
  bioinformaticsFindings: string[]
  biochemistryFindings: string[]
  literatureFindings: string[]
  literatureSourceTypes?: string[]
  crossModalCandidates: import('../types').CrossModalCandidate[]
  integrationCandidates: { direction: string; score?: number; notes?: string; [key: string]: unknown }[]
  integrationReportSummary?: string
  roundStatus: 'completed' | 'partial' | 'failed' | 'skipped'
  evidenceStatus: 'substantive' | 'empty' | 'failed'
  directionCoverageEligible?: boolean
  bioinformaticsEvidenceVerified?: boolean
  evidenceExecutionIds: string[]
  evidenceNotes: string[]
  evidenceGateFindings: Record<string, unknown>[]
  evidenceGateDegraded?: boolean
  lineageId: string
  branchId?: string
  branchLabel?: string
  restoredFromSnapshotId?: string
  directionKey: string
  resultIdentityKey: string
  waitPolicy?: 'manual' | 'countdown' | 'no_wait'
}

export interface EscalationOption {
  label: string
  description?: string
  action: Record<string, unknown>
}

export interface EscalationQuestion {
  text: string
  options: EscalationOption[]
  recommended?: number | null
  whyAsking?: string
  impactIfWrong?: string
}

export interface BlockingReason { code: string; detail: string; requiresHuman: boolean }

export interface TextAnswerProposal {
  token: string
  text: string
  action: Record<string, unknown>
  scope: { session_id: string; lineage_id: string; escalation_id: string; gate_instance_id: string | null;
    question_revision: number; presentation_revision: number | null }
}

export interface EscalationRequest {
  pendingTextProposal?: TextAnswerProposal | null
  reasons?: BlockingReason[]
  id: string
  context?: 'gate' | 'batch_review' | 'mid_batch'
  subcontext?: string
  publicationReady?: boolean
  gate: string | null
  gateInstanceId: string | null
  dispatchId?: string | null
  reviewId?: string | null
  roundNumber: number
  stage: string
  question: EscalationQuestion
  hardTrigger?: string | null
  category: 'hard' | 'authority' | 'judgement'
  citedRedLines: string[]
  status: 'queued' | 'open' | 'answered' | 'withdrawn' | 'timed_out'
  decisionId?: string | null
  answeredBy?: 'user' | 'timer' | null
  freeTextFollowupCount: number
  followupQuestion?: string | null
  mode: 'legacy' | 'manual' | 'tiered'
  mandateVersion: number
  questionRevision: number
  softTimeoutSeconds?: number | null
  // Frozen batch-review timer policy captured when the review began.  The
  // source and window never change while the row waits, so the UI can explain
  // an inherited legacy round wait or a soft limit without re-deriving it.
  timeoutSource?: 'soft' | 'round_wait' | 'unattended' | null
  timeoutSeconds?: number | null
  capturedRoundWaitSeconds?: number | null
  deadlineAt?: string | null
  createdAt: string
}

export interface ResearchMandate {
  version: number
  objectiveId: string
  objective: string
  constraints: string[]
  redLines: Array<{ id: string; text: string }>
  reservedDecisions: string[]
  autonomy: 'legacy' | 'manual' | 'tiered'
  softEscalationTimeoutSeconds: number
  unattendedHardWaitSeconds: number | null
  budget?: {
    maxAdditionalCycles: number
    maxDirectionRounds: number | null
    maxWallClockMinutes: number | null
  }
  cohortAuthorization?: {
    allowedExcludedSamples: string[]
    allowedExcludedGroups: string[]
    allowedRegroupings: string[]
  } | null
  updatedAt: string
}

export interface GateDecisionRecord {
  id: string
  gate: string
  roundNumber: number
  stage: string
  gateInstanceId?: string | null
  actor: 'user' | 'co_pi' | 'timer'
  delegatedBy?: 'user' | 'timer' | null
  mode: 'legacy' | 'manual' | 'tiered'
  action: Record<string, unknown>
  rationale: string
  claimIds: string[]
  escalationId?: string | null
  mandateVersion?: number | null
  snapshotId?: string | null
  createdAt: string
}

/** Why a pending gate has no live deadline but still needs a user decision. */
export type GateTimingSource = 'offline_expired' | 'unverifiable'

export interface GateProtocol {
  reasons?: BlockingReason[]
  gate: string | null
  instanceId: string | null
  mode: 'legacy' | 'manual' | 'tiered' | null
  ready: boolean
  questionRevision: number | null
  presentationRevision?: number | null
  planId?: string | null
  waitSeconds?: number | null
  deadlineAt?: string | null
  remainingSeconds?: number | null
  /** ``offline_expired`` / ``unverifiable``: the countdown cannot decide. */
  timingSource?: GateTimingSource | null
  hardWait?: boolean
  hardWaitReason?: string | null
  requiresExplicitUser?: boolean
  paused?: boolean
  presentationReady?: boolean
  originRequired?: boolean
  triggerCode?: string | null
  triggerDetail?: string | null
  triggerInputDigest?: string | null
  sampleConflicts?: Array<Record<string, unknown>> | null
  /** ``answer_received`` while a durable answer waits for its consumer. */
  answerState?: string | null
  /** True when the saved answer has no live workflow to apply it. */
  resumeRequired?: boolean
  /**
   * Why a cold page must resume work (§7.2.4): ``supplementary_pending`` when
   * the retired request still has to run, ``supplementary_finishing`` when
   * only its successor publication (and, for the direction gate, its report)
   * is left.  ``resumeTarget`` names that request; it is not an answer.
   */
  resumeReason?: string | null
  resumeTarget?: { kind: string; request_id: string } | null
  supplementaryRequestId?: string | null
  supplementaryPhase?: 'execute' | 'report' | 'publish' | string | null
  clientRequestId?: string | null
  lineageId?: string | null
  stateVersion?: number | null
}

export interface Session {
  id: string
  name: string
  status: TaskStatus
  currentRound: number
  createdAt: string
  instruction: string
  analysisPhase?: 'exploration' | 'innovation' | 'integration'
  treatmentGroups: TreatmentGroup[]
  dataFiles: DataFile[]
  biochemistryIndicators: BiochemistryIndicator[]
  roundResults: RoundResult[]
  finalSummary?: string
  // Publication-quality outputs
  publicationFigures?: PublicationFigure[]
  publicationTables?: PublicationTable[]
  figureRevisionTasks?: FigureRevisionTask[]
  bulkInputProfiles?: BulkInputProfile[]
  methodDecisions?: MethodDecision[]
  graphicAbstract?: GraphicAbstract
  integratedReport?: string
  integratedReportPublication?: IntegratedReportPublication
  explorationReportUrl?: string
  integrationReportUrl?: string
  multiDirectionCorrelation?: string
  restoreBranchId?: string
  stateVersion?: number
  /** Projection of the host-owned NotebookState persistence lifecycle. */
  runtimePersistence?: Record<string, unknown>
  /** Persisted warning for a Pause whose runtime could not be saved. */
  pauseWarning?: 'runtime_not_persisted' | null
  // Species inference state
  species?: string
  speciesResolved?: boolean
  speciesGenesValidated?: boolean
  researchMandate?: ResearchMandate
  escalations?: EscalationRequest[]
  gateDecisionRecords?: GateDecisionRecord[]
  gateProtocol?: GateProtocol
  planFormat?: 'structured' | 'text'
  planReadOnly?: boolean
  planVersions?: PlanVersionSummary[]
  batchReviews?: BatchReviewSummary[]
  cohortDeclarations?: CohortDeclarationSummary[]
  roundLoopPublic?: RoundLoopPublic
  batchSummaries?: BatchSummary[]
  batchReviewPublic?: BatchReviewPublic | null
  midBatchPublic?: MidBatchPublic | null
  currentPlan?: CurrentPlanSummary | null
  unifiedReviewHistory?: UnifiedReviewHistoryEntry[]
}

/** One B8-lite checklist item the approved plan version commits to. */
export interface PlanDeliverable {
  id: string
  kind: 'figure' | 'table' | 'method'
  text: string
}

export const MAX_PLAN_DELIVERABLES = 20

/**
 * Keep only well-formed B8-lite checklist items: trimmed non-blank id and text,
 * a known kind, unique ids and at most 20 entries. Older plans have none.
 */
export function normalizePlanDeliverables(raw: unknown): PlanDeliverable[] {
  if (!Array.isArray(raw)) return []
  const items: PlanDeliverable[] = []
  const seen = new Set<string>()
  for (const entry of raw) {
    if (!entry || typeof entry !== 'object') continue
    const record = entry as Record<string, unknown>
    const id = typeof record.id === 'string' ? record.id.trim() : ''
    const text = typeof record.text === 'string' ? record.text.trim() : ''
    const kind = record.kind
    if (!id || !text) continue
    if (kind !== 'figure' && kind !== 'table' && kind !== 'method') continue
    if (seen.has(id)) continue
    seen.add(id)
    items.push({ id, kind, text })
    if (items.length >= MAX_PLAN_DELIVERABLES) break
  }
  return items
}

export interface CurrentPlanSummary {
  id: string
  stage: string
  status: string
  body?: string | null
  changeExplanation?: string | null
  approvedBy?: string | null
  cohortDeclarationId?: string | null
  /** Empty on older plans; B8-lite coverage is then inactive. */
  deliverables?: PlanDeliverable[]
}

export interface BatchReviewPublic {
  ready: boolean
  escalationId: string
  gateInstanceId?: string | null
  dispatchId: string
  reviewId: string
  roundNumber: number
  stage: string
  status: string
  questionRevision: number
  question: EscalationQuestion
  followupQuestion?: string | null
  deadlineAt?: string | null
}

export interface MidBatchPublic {
  ready: boolean
  escalationId: string
  parkId: string
  dispatchId: string
  roundNumber: number
  stage: string
  status: string
  parkStatus: string
  questionRevision: number
  questionDigest: string
  question: EscalationQuestion
  followupQuestion?: string | null
  deadlineAt?: string | null
}

export interface PlanVersionSummary {
  id: string
  status: string
  stage: string
  approvedBy?: string | null
  revisionOf?: string | null
  changeExplanation?: string | null
  overview: string
  bodyLength: number
  planFormat?: 'structured' | 'text'
  createdAt?: string
  approvedAt?: string | null
}

export interface BatchReviewSummary {
  id: string
  reviewAttemptId: string
  dispatchId: string
  roundNumber: number
  planId: string
  planVersion: string
  actor: string
  controlAction: string
  reasoning: string
  requestedChanges?: string | null
  continuation?: string | null
  reviewStatus: string
  reviewAvailable: boolean
  lineageId: string
  createdAt?: string
}

export interface UnifiedReviewHistoryEntry {
  id: string
  reviewAttemptId: string
  dispatchId: string
  roundNumber: number
  planId: string
  planVersion: string
  actor: string
  controlAction: string
  continuation?: string | null
  reasoning: string
  requestedChanges?: string | null
  roundStatus?: string | null
  reviewStatus: string
  reviewAvailable: boolean
  lineageId: string
  createdAt?: string
  superseded?: boolean
}

export interface CohortDeclarationSummary {
  id: string
  planId: string
  planVersion: string
  scope: 'full' | 'subset'
  excludedSamples: string[]
  excludedGroups: string[]
  regrouping?: string | null
  subsetRule?: string | null
  mandateVersion?: number | null
  acceptedBy?: string | null
  labelsVerified?: boolean | null
  labelsSourceChanged?: boolean | null
  createdAt?: string
}

export interface BatchSummary {
  dispatchId: string
  roundNumber: number
  budgetScope: string
  stage: string
  planId: string
  planVersion: string
  kind: string
  origin: string
  state: string
  resultStatus?: string | null
  reviewStatus: string
  reviewAction?: string | null
  reviewActor?: string | null
  reviewContinuation?: string | null
  reviewReasoning?: string
  declaration?: CohortDeclarationSummary | null
  additionalExecutionCyclesUsed: number
  additionalExecutionCyclesLimit: number
  lineageId: string
}

export interface RoundLoopPublic {
  phase: string
  pendingReviewDispatchId?: string | null
  pendingReviewStatus?: string | null
  pendingReviewEscalationId?: string | null
  additionalExecutionCyclesUsed?: number | null
  additionalExecutionCyclesLimit?: number | null
  budgetScope?: string | null
  wallClockExhausted?: boolean
  gateSupplementaryBlocked?: boolean
  budgetBlockedCodes?: string[]
  currentPlanId?: string | null
  currentPlanStage?: string | null
  currentPlanApprovedBy?: string | null
  userSummaryRequested?: boolean
  pendingRevision?: Record<string, unknown> | null
  roundStopRecommendation?: Record<string, unknown> | null
  readOnly?: boolean
  structuredNotice?: string | null
  batchSummaries?: BatchSummary[]
}

export interface AgentPrompts {
  pi: string
  pathology: string
  bioinformatics: string
  biochemistry: string
  literature: string
  painter: string
  supervisor: string
  technique: string
}

export interface AgentModels {
  pi: string
  pathology: string
  bioinformatics: string
  biochemistry: string
  literature: string
  painter: string
  supervisor: string
  technique: string
}

export interface AgentTemperatures {
  pi: number
  pathology: number
  bioinformatics: number
  biochemistry: number
  literature: number
  painter: number
  supervisor: number
  technique: number
}

export interface AgentServerConfig {
  fallbackBaseUrl?: string
  llmBaseUrl: string
  apiKey: string
  contextWindow?: number
  effectiveContextWindow?: number
}

export interface AgentVisionSettings {
  pi: boolean
  pathology: boolean
  bioinformatics: boolean
  biochemistry: boolean
  literature: boolean
  painter: boolean
  supervisor: boolean
  technique: boolean
}

export const DEFAULT_VISION_SETTINGS: AgentVisionSettings = {
  pi: true,
  pathology: true,
  bioinformatics: true,
  biochemistry: true,
  literature: false,
  painter: true,
  supervisor: true,
  technique: false,
}

// Default models
export const DEFAULT_MODELS: AgentModels = {
  pi: 'gpt-5.6-sol',
  pathology: 'gemini-3.1-pro-preview',
  bioinformatics: 'gpt-5.6-sol',
  biochemistry: 'gemini-3.1-pro-preview',
  literature: 'gpt-5.4-mini',
  painter: 'gpt-image-2',
  supervisor: 'gpt-5.4-mini',
  technique: 'gpt-5.4-mini'
}

// Default temperatures
// Low temperature (0.1-0.3): More deterministic, objective analysis
// High temperature (0.5-0.7): More creative, diverse exploration
export const DEFAULT_TEMPERATURES: AgentTemperatures = {
  pi: 0.5,           // PI can be more creative in synthesis and planning
  pathology: 0.2,    // Pathology needs objective, consistent analysis
  bioinformatics: 0.1, // Bioinformatics must be highly deterministic
  biochemistry: 0.2,  // Biochemistry needs objective interpretation
  literature: 0.6,   // Literature search can explore more broadly
  painter: 0.7,       // Painter benefits from creative variation in image generation
  supervisor: 0.1,   // Supervisor needs high-certainty evaluation
  technique: 0.1     // Technique needs precise documentation lookup
}

export interface LlmFailureInfo {
  agent: string
  model: string
  llmServer: string
  error: string
  failureKind?: string
  questionToken?: string
  allowedActions?: string[]
  replanAvailable?: boolean
  nodeName: string
  generation: number
  waitSeconds?: number
  reason?: 'llm_failure' | 'agent_disabled' | 'marker_db_missing'
}

export interface SpeciesInputInfo {
  source: 'pi_inference' | 'gene_validation'
  suggestions: string[]
  context: string
  prompt_id?: string
  promptId?: string
  attempt?: number
  round?: number
  species?: string
  sampleGenes?: string[]
  piAssessment?: string
  likelySpecies?: string
}

export interface ExplorationFailedInfo {
  round: number
  reason: string
  message?: string
}
