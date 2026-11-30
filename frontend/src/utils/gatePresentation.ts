import type { Message } from '../stores/domain'
import type {
  CurrentPlanSummary, GateProtocol, GateTimingSource, Session,
} from '../stores/domain'
import { normalizePlanDeliverables } from '../stores/domain'
import type { PlanDeliverable } from '../stores/domain'
import type { RawGateProtocol } from '../types'
import { normalizeTimingSource, transformGateProtocol } from './transformLoadResponse'



/**
 * Presentation identity shared by a gate protocol, a gate message and a
 * prepare response. The server publishes one identity per presentation and
 * rejects answers that carry any other one.
 */
export interface GatePresentationIdentity {
  gate: string | null
  instanceId: string | null
  presentationRevision: number | null
  planId: string | null
  lineageId?: string | null
  stateVersion?: number | null
}

export interface PlanFigureRequirement {
  figure_type: string
  description: string
  minimum_count: number
  platform_baseline?: '' | 'annotation' | 'batch' | 'cluster' | 'markers'
}

export interface PlanPresentationPlan {
  id: string
  phase: string
  stage: string
  body?: string
  change_explanation?: string | null
  approved_by?: string | null
  cohort_declaration_id?: string | null
  overview: string
  steps: Array<{
    id: number
    title: string
    method: string
    input: string
    expected_output: string
    rationale: string
    figure_requirements?: PlanFigureRequirement[]
    allow_text_only?: boolean
    text_only_reason?: string
    depends_on: number[]
    status: string
  }>
  key_decision_points: string[]
  expected_runtime: string
  status: string
  /** B8-lite checklist shown in the user plan review; empty when inactive. */
  deliverables?: PlanDeliverable[]
}

/** The plan-gate material needed to render one concrete presentation. */
export interface PreparedPlanReviewData {
  plan: PlanPresentationPlan | null
  dialogue_html?: string
  phase?: string
  round?: number
  stage?: string
  wait_seconds?: number | null
  gate_instance_id?: string | null
  presentation_revision?: number | null
  plan_id?: string | null
  deadline_at?: string | null
  /** The presentation's clock expired offline or cannot be verified. */
  timing_source?: GateTimingSource | null
  hard_wait?: boolean
  hard_wait_reason?: string | null
  requires_explicit_user?: boolean
  trigger_code?: string | null
  trigger_detail?: string | null
  sample_conflicts?: Array<Record<string, unknown>> | null
  lineage_id?: string | null
  state_version?: number | null
  content_loading?: boolean
}

export interface PreparedGatePresentation {
  /** Identity of the material returned by this prepare call. */
  identity: GatePresentationIdentity
  data: PreparedPlanReviewData | null
  prepared: boolean
  pending: boolean
  retryAfterMs: number | null
  answerState: string | null
  resumeRequired: boolean
  clientRequestId: string | null
  stateVersion: number | null
  lineageId: string | null
  reason: string | null
}

export interface GateAnswerReceipt {
  gate: string | null
  instanceId: string | null
  presentationRevision: number | null
  planId: string | null
  clientRequestId: string | null
  lineageId: string | null
  stateVersion: number | null
  /** The saved answer has no live consumer, so a Resume must start one. */
  resumeRequired: boolean
}

export interface ResumeExpectation {
  client_request_id?: string
  gate?: string
  gate_instance_id?: string
  presentation_revision?: number
  plan_id?: string
  lineage_id?: string
  state_version?: number
  /**
   * The supplementary request a cold page must start (§7.2.4).  A retired
   * display's request is its own resume target, so the automatic Resume has to
   * name it or the server cannot tell it from an unanswered gate.
   */
  supplementary_request_id?: string
  origin: 'user'
}

/**
 * The server's public ``/resume`` schema for an automatic rent receipt resume
 * (``ResumeRequest``): the same plain field names the browser has always sent.
 * Keep one canonical payload instead of translating to ``expected_*`` aliases;
 * extra local hints (origin, plan id, state version) are not part of it.
 */
export function resumeRequestBody(
  expectation: ResumeExpectation | null | undefined,
): Record<string, unknown> {
  if (!expectation) return {}
  const body: Record<string, unknown> = {}
  if (expectation.gate) body.gate = expectation.gate
  if (expectation.gate_instance_id) {
    body.gate_instance_id = expectation.gate_instance_id
  }
  if (expectation.presentation_revision != null) {
    body.presentation_revision = expectation.presentation_revision
  }
  if (expectation.lineage_id) body.lineage_id = expectation.lineage_id
  if (expectation.client_request_id) {
    body.client_request_id = expectation.client_request_id
  }
  if (expectation.supplementary_request_id) {
    body.supplementary_request_id = expectation.supplementary_request_id
  }
  return body
}

const GATE_KIND_ALIASES: Record<string, string> = {
  direction_selection: 'direction',
  integration_selection: 'integration',
  round_wait: 'round_acceptance',
  annotation_confirmation: 'annotation',
}

export function normalizeGateKind(gate: string | null | undefined): string {
  if (!gate) return ''
  return GATE_KIND_ALIASES[gate] ?? gate
}

export function sessionLineage(session: Session | null | undefined): string {
  return session?.restoreBranchId || 'main'
}

export function presentationIdentityFromProtocol(
  protocol: GateProtocol | null | undefined,
): GatePresentationIdentity {
  return {
    gate: protocol?.gate ?? null,
    instanceId: protocol?.instanceId ?? null,
    presentationRevision: protocol?.presentationRevision ?? null,
    planId: protocol?.planId ?? null,
    lineageId: protocol?.lineageId ?? null,
    stateVersion: protocol?.stateVersion ?? null,
  }
}

export function identityFromPlanData(
  data: PreparedPlanReviewData | null | undefined,
): GatePresentationIdentity | null {
  if (!data) return null
  return {
    gate: null,
    instanceId: data.gate_instance_id ?? null,
    presentationRevision: data.presentation_revision ?? null,
    planId: data.plan_id ?? data.plan?.id ?? null,
    lineageId: data.lineage_id ?? null,
    stateVersion: data.state_version ?? null,
  }
}

export function presentationIdentityKey(
  identity: GatePresentationIdentity | null | undefined,
): string {
  if (!identity) return ''
  return [
    normalizeGateKind(identity.gate),
    identity.instanceId ?? '',
    identity.presentationRevision ?? '',
    identity.planId ?? '',
  ].join(':')
}

/** Two identities name the same presentation (gate kind aliases included). */
export function samePresentationIdentity(
  left: GatePresentationIdentity | null | undefined,
  right: GatePresentationIdentity | null | undefined,
): boolean {
  if (!left || !right) return false
  if (left.instanceId && right.instanceId && left.instanceId !== right.instanceId) {
    return false
  }
  if (
    left.presentationRevision != null
    && right.presentationRevision != null
    && left.presentationRevision !== right.presentationRevision
  ) return false
  if (left.planId && right.planId && left.planId !== right.planId) return false
  const leftGate = normalizeGateKind(left.gate)
  const rightGate = normalizeGateKind(right.gate)
  return !leftGate || !rightGate || leftGate === rightGate
}

export function isAnswerReceived(
  protocol: GateProtocol | null | undefined,
): boolean {
  return protocol?.answerState === 'answer_received'
    || Boolean(protocol?.resumeRequired && !protocol.supplementaryRequestId)
}

export function answerReceiptFromProtocol(
  protocol: GateProtocol | null | undefined,
): GateAnswerReceipt | null {
  if (!isAnswerReceived(protocol)) return null
  return {
    gate: protocol?.gate ?? null,
    instanceId: protocol?.instanceId ?? null,
    presentationRevision: protocol?.presentationRevision ?? null,
    planId: protocol?.planId ?? null,
    clientRequestId: protocol?.clientRequestId ?? null,
    lineageId: protocol?.lineageId ?? null,
    stateVersion: protocol?.stateVersion ?? null,
    resumeRequired: Boolean(protocol?.resumeRequired),
  }
}

export function receiptKey(
  session: Session | null | undefined,
  receipt: GateAnswerReceipt,
): string {
  return [
    session?.id ?? '',
    sessionLineage(session),
    normalizeGateKind(receipt.gate),
    receipt.instanceId ?? '',
    receipt.presentationRevision ?? '',
    receipt.clientRequestId ?? '',
  ].join(':')
}

export function resumeExpectation(
  receipt: GateAnswerReceipt,
): ResumeExpectation {
  return {
    origin: 'user',
    ...(receipt.clientRequestId
      ? { client_request_id: receipt.clientRequestId } : {}),
    ...(receipt.gate ? { gate: receipt.gate } : {}),
    ...(receipt.instanceId
      ? { gate_instance_id: receipt.instanceId } : {}),
    ...(receipt.presentationRevision != null
      ? { presentation_revision: receipt.presentationRevision } : {}),
    ...(receipt.planId ? { plan_id: receipt.planId } : {}),
    ...(receipt.lineageId ? { lineage_id: receipt.lineageId } : {}),
    ...(receipt.stateVersion != null
      ? { state_version: receipt.stateVersion } : {}),
  }
}

function numberOrNull(value: unknown): number | null {
  return typeof value === 'number' && Number.isFinite(value) ? value : null
}

function stringOrNull(value: unknown): string | null {
  return typeof value === 'string' && value ? value : null
}

function messageIdentity(content: Record<string, unknown>): GatePresentationIdentity {
  const plan = content.plan as Record<string, unknown> | null | undefined
  return {
    gate: stringOrNull(content.gate),
    instanceId: stringOrNull(content.instance_id)
      ?? stringOrNull(content.gate_instance_id),
    presentationRevision: numberOrNull(content.presentation_revision),
    planId: stringOrNull(content.plan_id) ?? stringOrNull(plan?.id),
    lineageId: stringOrNull(content.lineage_id),
    stateVersion: numberOrNull(content.state_version),
  }
}

/**
 * Whether this plan message belongs to the presentation the store currently
 * considers authoritative. A message without identity can never prove that.
 */
export function planMessageMatchesProtocol(
  content: Record<string, unknown>,
  protocol: GateProtocol | null | undefined,
  session: Session | null | undefined,
  storeVersion?: number | null,
): boolean {
  if (!protocol) return false
  const identity = messageIdentity(content)
  if (identity.instanceId == null && identity.presentationRevision == null) {
    return false
  }
  if (
    identity.lineageId
    && identity.lineageId !== sessionLineage(session)
  ) return false
  if (
    identity.stateVersion != null
    && storeVersion != null
    && identity.stateVersion < storeVersion
  ) return false
  if (
    identity.instanceId && protocol.instanceId
    && identity.instanceId !== protocol.instanceId
  ) return false
  if (
    identity.presentationRevision != null
    && protocol.presentationRevision != null
    && identity.presentationRevision !== protocol.presentationRevision
  ) return false
  if (
    identity.planId && protocol.planId && identity.planId !== protocol.planId
  ) return false
  const gate = identity.gate
  if (gate && protocol.gate && normalizeGateKind(gate) !== normalizeGateKind(protocol.gate)) {
    return false
  }
  return true
}

export function findCurrentPlanMessage(
  messages: Message[],
  session: Session | null | undefined,
  storeVersion?: number | null,
): { message: Message; data: PreparedPlanReviewData } | null {
  const protocol = session?.gateProtocol
  for (let index = messages.length - 1; index >= 0; index -= 1) {
    const message = messages[index]
    if (message.type !== 'plan_review') continue
    const content = message.content
    if (!content || typeof content !== 'object') continue
    const record = content as Record<string, unknown>
    // With no published identity there is nothing to compare: the newest
    // plan message is the only material the page has.
    if (
      protocol
      && !planMessageMatchesProtocol(record, protocol, session, storeVersion)
    ) continue
    const data = planReviewDataFromMessage(record)
    if (data) return { message, data }
  }
  return null
}

function normalizePlan(
  raw: Record<string, unknown> | null | undefined,
): PlanPresentationPlan | null {
  if (!raw || typeof raw !== 'object') return null
  const steps = Array.isArray(raw.steps) ? raw.steps : []
  return {
    id: String(raw.id ?? ''),
    phase: String(raw.phase ?? ''),
    stage: String(raw.stage ?? ''),
    body: (raw.body as string | null | undefined) ?? undefined,
    change_explanation:
      (raw.change_explanation as string | null | undefined) ?? null,
    approved_by: (raw.approved_by as string | null | undefined) ?? null,
    cohort_declaration_id:
      (raw.cohort_declaration_id as string | null | undefined) ?? null,
    overview: String(raw.overview ?? ''),
    steps: steps.map((item) => {
      const step = item as Record<string, unknown>
      return {
        id: Number(step.id ?? 0),
        title: String(step.title ?? ''),
        method: String(step.method ?? ''),
        input: String(step.input ?? ''),
        expected_output: String(step.expected_output ?? ''),
        rationale: String(step.rationale ?? ''),
        figure_requirements: Array.isArray(step.figure_requirements)
          ? (step.figure_requirements as Array<Record<string, unknown>>).map(
            (requirement) => ({
              figure_type: String(requirement.figure_type ?? ''),
              description: String(requirement.description ?? ''),
              minimum_count: Number(requirement.minimum_count ?? 0),
              ...(requirement.platform_baseline
                ? {
                    platform_baseline: requirement.platform_baseline as
                      PlanFigureRequirement['platform_baseline'],
                  }
                : {}),
            }),
          )
          : undefined,
        allow_text_only: step.allow_text_only as boolean | undefined,
        text_only_reason: step.text_only_reason as string | undefined,
        depends_on: Array.isArray(step.depends_on)
          ? step.depends_on.map(Number) : [],
        status: String(step.status ?? ''),
      }
    }),
    key_decision_points: Array.isArray(raw.key_decision_points)
      ? raw.key_decision_points.map(String) : [],
    expected_runtime: String(raw.expected_runtime ?? ''),
    status: String(raw.status ?? ''),
    deliverables: normalizePlanDeliverables(raw.deliverables),
  }
}

export function planReviewDataFromMessage(
  content: Record<string, unknown>,
): PreparedPlanReviewData | null {
  const plan = normalizePlan(
    content.plan as Record<string, unknown> | null | undefined,
  )
  if (!plan && !content.plan_id && !content.plan) return null
  return {
    plan,
    dialogue_html: typeof content.dialogue_html === 'string'
      ? content.dialogue_html : '',
    phase: typeof content.phase === 'string' ? content.phase : '',
    round: numberOrNull(content.round) ?? undefined,
    stage: typeof content.stage === 'string' ? content.stage : '',
    wait_seconds: numberOrNull(content.wait_seconds),
    gate_instance_id: stringOrNull(content.gate_instance_id)
      ?? stringOrNull(content.instance_id),
    presentation_revision: numberOrNull(content.presentation_revision),
    plan_id: stringOrNull(content.plan_id) ?? plan?.id ?? null,
    deadline_at: stringOrNull(content.deadline_at),
    timing_source: normalizeTimingSource(content.timing_source),
    hard_wait: Boolean(content.hard_wait),
    hard_wait_reason: stringOrNull(content.hard_wait_reason),
    requires_explicit_user: Boolean(content.requires_explicit_user),
    trigger_code: stringOrNull(content.trigger_code),
    trigger_detail: stringOrNull(content.trigger_detail),
    sample_conflicts: Array.isArray(content.sample_conflicts)
      ? content.sample_conflicts as Array<Record<string, unknown>>
      : null,
    lineage_id: stringOrNull(content.lineage_id),
    state_version: numberOrNull(content.state_version),
  }
}

/** Plan material already saved on the session, used when prepare only returns
 * identity (older servers) or the message stream no longer has the body. */
export function planReviewDataFromSession(
  session: Session | null | undefined,
  protocol?: GateProtocol | null,
): PreparedPlanReviewData | null {
  // The plan summary has no presentation revision. Once a gate publishes an
  // identity, only its matching message or prepare response supplies the body.
  const identity = presentationIdentityFromProtocol(protocol ?? session?.gateProtocol)
  if (identity.instanceId && identity.presentationRevision != null) return null
  const plan: CurrentPlanSummary | null | undefined = session?.currentPlan
  if (!plan || !plan.body) return null
  const protocolPlanId = protocol?.planId ?? session?.gateProtocol?.planId ?? null
  if (protocolPlanId && plan.id && plan.id !== protocolPlanId) return null
  return {
    plan: {
      id: plan.id,
      phase: session?.analysisPhase ?? '',
      stage: plan.stage,
      body: plan.body,
      change_explanation: plan.changeExplanation ?? null,
      approved_by: plan.approvedBy ?? null,
      cohort_declaration_id: plan.cohortDeclarationId ?? null,
      overview: '',
      steps: [],
      key_decision_points: [],
      expected_runtime: '',
      status: plan.status,
      deliverables: normalizePlanDeliverables(plan.deliverables),
    },
    dialogue_html: '',
    phase: session?.analysisPhase ?? '',
    round: session?.currentRound,
    stage: plan.stage,
    wait_seconds: protocol?.waitSeconds ?? null,
    gate_instance_id: protocol?.instanceId ?? null,
    presentation_revision: protocol?.presentationRevision ?? null,
    plan_id: plan.id,
    deadline_at: protocol?.deadlineAt ?? null,
    timing_source: protocol?.timingSource ?? null,
    hard_wait: Boolean(protocol?.hardWait),
    hard_wait_reason: protocol?.hardWaitReason ?? null,
    requires_explicit_user: Boolean(protocol?.requiresExplicitUser),
    trigger_code: protocol?.triggerCode ?? null,
    trigger_detail: protocol?.triggerDetail ?? null,
    sample_conflicts: protocol?.sampleConflicts ?? null,
    lineage_id: protocol?.lineageId ?? sessionLineage(session),
    state_version: protocol?.stateVersion ?? null,
  }
}

function prepareRaw(data: Record<string, unknown>): Record<string, unknown> {
  // ``material`` is the server's canonical presentation body; ``presentation``
  // is the same body name used by earlier builds. The canonical envelope wins
  // so a response carrying both can never mix two presentations.
  const material = data.material
  const legacy = data.presentation
  const nested = material && typeof material === 'object'
    ? material
    : legacy && typeof legacy === 'object'
      ? legacy
      : null
  if (nested) {
    return {
      ...data,
      ...(nested as Record<string, unknown>),
    }
  }
  return data
}

function pendingAnswerFields(
  raw: Record<string, unknown>,
): Record<string, unknown> | null {
  const pending = raw.pending_answer
  return pending && typeof pending === 'object'
    ? pending as Record<string, unknown>
    : null
}

/**
 * Build the protocol fields carried by a successful prepare response. The
 * response is the flat public protocol (current servers) plus either the
 * canonical ``material`` body or the legacy ``presentation`` body.
 */
export function protocolFromPrepareResponse(
  data: Record<string, unknown> | null | undefined,
  base: GateProtocol | null | undefined,
): GateProtocol | undefined {
  if (!data) return undefined
  const raw = prepareRaw(data)
  const pending = pendingAnswerFields(raw)
  const nestedProtocol = raw.gate_protocol
  const source = nestedProtocol && typeof nestedProtocol === 'object'
    ? {
        ...(pending ?? {}),
        ...(nestedProtocol as Record<string, unknown>),
      }
    : raw
  const transformed = transformGateProtocol(source as unknown as RawGateProtocol)
  if (!transformed) return undefined
  const identityPresent = Boolean(
    (source.gate ?? pending?.gate ?? base?.gate)
    || (source.instance_id ?? pending?.instance_id ?? base?.instanceId)
    || (source.gate_instance_id ?? pending?.gate_instance_id ?? base?.instanceId)
    || (source.presentation_revision ?? pending?.presentation_revision
      ?? base?.presentationRevision) != null,
  )
  if (!identityPresent) return undefined
  // A published response owns its timing cause even when it is empty (an
  // ordinary wait); only a response that omits the field may keep the base.
  const hasPublishedTimingSource = Object.prototype.hasOwnProperty.call(
    source, 'timing_source',
  ) || Object.prototype.hasOwnProperty.call(raw, 'timing_source')
  const publishedTimingSource = Object.prototype.hasOwnProperty.call(
    source, 'timing_source',
  ) ? source.timing_source : raw.timing_source
  const merged: GateProtocol = {
    ...(base ?? {
      gate: null,
      instanceId: null,
      mode: null,
      ready: false,
      questionRevision: null,
    }),
    ...transformed,
    gate: transformed.gate ?? stringOrNull(pending?.gate) ?? base?.gate ?? null,
    instanceId: transformed.instanceId
      ?? stringOrNull(pending?.instance_id)
      ?? stringOrNull(source.gate_instance_id)
      ?? base?.instanceId ?? null,
    ready: transformed.ready || Boolean(source.prepared ?? data.prepared)
      || Boolean(base?.ready),
    questionRevision: transformed.questionRevision ?? base?.questionRevision ?? null,
    presentationRevision:
      transformed.presentationRevision
      ?? numberOrNull(pending?.presentation_revision)
      ?? base?.presentationRevision ?? null,
    planId: transformed.planId ?? base?.planId ?? null,
    timingSource: hasPublishedTimingSource
      ? normalizeTimingSource(publishedTimingSource)
      : transformed.timingSource ?? base?.timingSource ?? null,
    stateVersion:
      transformed.stateVersion ?? numberOrNull(source.state_version) ?? base?.stateVersion ?? null,
    lineageId:
      transformed.lineageId ?? stringOrNull(source.lineage_id)
      ?? stringOrNull(pending?.lineage_id) ?? base?.lineageId ?? null,
    clientRequestId:
      transformed.clientRequestId
      ?? stringOrNull(pending?.client_request_id)
      ?? base?.clientRequestId ?? null,
  }
  return merged
}

export function preparedPresentationFromResponse(
  data: Record<string, unknown>,
  session: Session | null | undefined,
  base: GateProtocol | null | undefined,
): PreparedGatePresentation {
  const raw = prepareRaw(data)
  const pendingAnswer = pendingAnswerFields(raw)
  const nestedProtocol = raw.gate_protocol
  const protocolSource = nestedProtocol && typeof nestedProtocol === 'object'
    ? nestedProtocol as Record<string, unknown>
    : raw
  const rawPlan = (raw.plan ?? raw.plan_material) as
    Record<string, unknown> | null | undefined
  const planId = stringOrNull(raw.plan_id)
    ?? stringOrNull(rawPlan?.id)
    ?? stringOrNull(protocolSource.plan_id)
    ?? stringOrNull(pendingAnswer?.plan_id)
    ?? base?.planId
    ?? null
  const plan = normalizePlan(rawPlan) ?? (
    typeof raw.body === 'string' || typeof raw.plan_body === 'string'
      ? normalizePlan({
          id: planId ?? '',
          body: raw.body ?? raw.plan_body,
          stage: raw.stage ?? raw.plan_stage,
          status: raw.status ?? raw.plan_status,
        })
      : null
  )
  const instanceId = stringOrNull(raw.instance_id)
    ?? stringOrNull(raw.gate_instance_id)
    ?? stringOrNull(protocolSource.instance_id)
    ?? stringOrNull(protocolSource.gate_instance_id)
    ?? stringOrNull(pendingAnswer?.instance_id)
    ?? base?.instanceId
    ?? null
  const presentationRevision = numberOrNull(raw.presentation_revision)
    ?? numberOrNull(protocolSource.presentation_revision)
    ?? numberOrNull(pendingAnswer?.presentation_revision)
    ?? base?.presentationRevision
    ?? null
  const stateVersion = numberOrNull(raw.state_version)
    ?? numberOrNull(protocolSource.state_version)
    ?? base?.stateVersion
    ?? null
  const lineageId = stringOrNull(raw.lineage_id)
    ?? stringOrNull(protocolSource.lineage_id)
    ?? stringOrNull(pendingAnswer?.lineage_id)
    ?? sessionLineage(session)
  const gate = stringOrNull(raw.gate)
    ?? stringOrNull(protocolSource.gate)
    ?? stringOrNull(pendingAnswer?.gate)
    ?? base?.gate
    ?? null
  const identity: GatePresentationIdentity = {
    gate,
    instanceId,
    presentationRevision,
    planId,
    lineageId,
    stateVersion,
  }
  // Only actual plan content counts as material. An identity alone (for
  // example a direction gate's ``plan_id`` context field) must not make the
  // plan dialog believe it has a body it never received.
  const hasPlanMaterial = Boolean(
    plan || rawPlan || typeof raw.body === 'string'
    || typeof raw.plan_body === 'string',
  )
  const dataOut: PreparedPlanReviewData | null = hasPlanMaterial
    ? {
        plan,
        dialogue_html: typeof raw.dialogue_html === 'string'
          ? raw.dialogue_html : '',
        phase: typeof raw.phase === 'string'
          ? raw.phase
          : plan?.phase ?? '',
        round: numberOrNull(raw.round) ?? undefined,
        stage: typeof raw.stage === 'string'
          ? raw.stage
          : plan?.stage ?? '',
        wait_seconds: numberOrNull(raw.wait_seconds),
        gate_instance_id: instanceId,
        presentation_revision: presentationRevision,
        plan_id: planId,
        deadline_at: stringOrNull(raw.deadline_at),
        timing_source: normalizeTimingSource(raw.timing_source),
        hard_wait: Boolean(raw.hard_wait),
        hard_wait_reason: stringOrNull(raw.hard_wait_reason),
        requires_explicit_user: Boolean(raw.requires_explicit_user),
        trigger_code: stringOrNull(raw.trigger_code),
        trigger_detail: stringOrNull(raw.trigger_detail),
        sample_conflicts: Array.isArray(raw.sample_conflicts)
          ? raw.sample_conflicts as Array<Record<string, unknown>>
          : null,
        lineage_id: lineageId,
        state_version: stateVersion,
      }
    : null
  // ``presentation_pending`` / ``prepared: false`` are the explicit "not
  // published yet" contract. Older servers answer 200 with only the protocol,
  // and legacy clients treated that as ready; keep that behaviour.
  const explicitPending = raw.presentation_pending === true
    || raw.prepared === false
  const preparedFlag = !explicitPending && raw.presentation_ready !== false
  const answerState = stringOrNull(raw.answer_state)
    ?? stringOrNull(protocolSource.answer_state)
    ?? (pendingAnswer ? 'answer_received' : null)
  const resumeRequired = Boolean(
    raw.resume_required ?? protocolSource.resume_required,
  )
  const pending = !preparedFlag && !(answerState === 'answer_received' || resumeRequired)
  return {
    identity,
    data: dataOut,
    prepared: preparedFlag || answerState === 'answer_received' || resumeRequired,
    pending,
    retryAfterMs: numberOrNull(raw.retry_after_ms),
    answerState,
    resumeRequired,
    clientRequestId: stringOrNull(raw.client_request_id)
      ?? stringOrNull(protocolSource.client_request_id)
      ?? stringOrNull(pendingAnswer?.client_request_id),
    stateVersion,
    lineageId,
    reason: stringOrNull(raw.reason),
  }
}

/**
 * A prepare response may lose a race with a newer state the page already
 * applied. It must not overwrite that state in either direction.
 */
export function prepareResponseIsStale(
  data: Record<string, unknown> | null | undefined,
  options: {
    stateVersionAtRequest: number
    currentStateVersion: number
    session: Session | null | undefined
    currentProtocol?: GateProtocol | null
  },
): boolean {
  if (!data) return false
  const raw = prepareRaw(data)
  const responseVersion = numberOrNull(raw.state_version)
  const lineage = stringOrNull(raw.lineage_id)
  if (lineage && lineage !== sessionLineage(options.session)) return true
  const protocol = options.currentProtocol
  const versionFloor = Math.max(
    options.stateVersionAtRequest,
    options.currentStateVersion,
    protocol?.stateVersion ?? 0,
  )
  if (
    responseVersion != null
    && responseVersion < versionFloor
  ) return true
  const responseInstance = stringOrNull(raw.instance_id)
    ?? stringOrNull(raw.gate_instance_id)
  const responseRevision = numberOrNull(raw.presentation_revision)
  if (
    protocol?.instanceId
    && responseInstance
    && protocol.instanceId === responseInstance
    && protocol.presentationRevision != null
    && responseRevision != null
    && responseRevision < protocol.presentationRevision
  ) return true
  return false
}

export function answerReceiptFromResponse(
  data: Record<string, unknown> | null | undefined,
  fallback: GatePresentationIdentity,
  session: Session | null | undefined,
): GateAnswerReceipt | null {
  if (!data) return null
  const nested = [data.pending_answer, data.receipt, data.answer]
    .find((value): value is Record<string, unknown> => (
      Boolean(value) && typeof value === 'object'
    ))
  const source = nested ? { ...data, ...nested } : data
  const answerState = stringOrNull(source.answer_state)
    ?? (nested ? 'answer_received' : null)
  // Servers that publish the explicit flag decide whether a consumer exists.
  // A legacy answer-received response without the flag still needs its
  // historical automatic Resume.
  const resumeRequired = Object.prototype.hasOwnProperty.call(
    source, 'resume_required',
  )
    ? Boolean(source.resume_required)
    : answerState === 'answer_received'
  if (answerState !== 'answer_received' && !resumeRequired) return null
  // The pending answer is the receipt for the presentation that was answered;
  // when both an envelope and a pending answer describe it, the pending answer
  // wins over any material fields carried by the same response.
  const raw = nested
    ? { ...prepareRaw(data), ...nested }
    : prepareRaw(source)
  return {
    gate: stringOrNull(raw.gate) ?? fallback.gate,
    instanceId: stringOrNull(raw.instance_id)
      ?? stringOrNull(raw.gate_instance_id)
      ?? fallback.instanceId,
    presentationRevision: numberOrNull(raw.presentation_revision)
      ?? fallback.presentationRevision,
    planId: stringOrNull(raw.plan_id) ?? fallback.planId,
    clientRequestId: stringOrNull(raw.client_request_id),
    lineageId: stringOrNull(raw.lineage_id) ?? sessionLineage(session),
    stateVersion: numberOrNull(raw.state_version) ?? fallback.stateVersion ?? null,
    resumeRequired,
  }
}
