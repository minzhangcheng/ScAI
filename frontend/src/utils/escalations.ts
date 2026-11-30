import type { EscalationRequest, Session } from '../stores/domain'

export function openEscalation(
  session: Session | null | undefined,
): EscalationRequest | undefined {
  return (session?.escalations || []).find(row => row.status === 'open')
}

export function planGateName(session: Session | null | undefined): string {
  const protocolGate = session?.gateProtocol?.gate
  if (protocolGate === 'plan_revision') return 'plan_revision'
  const row = openEscalation(session)
  return row?.gate === 'plan_revision' ? 'plan_revision' : 'plan_review'
}

export function isPlanGate(gate: string | null | undefined): boolean {
  return gate === 'plan_review' || gate === 'plan_revision'
}

export function escalationForGate(
  session: Session | null | undefined,
  gate: string,
): EscalationRequest | undefined {
  return openEscalation(session)?.gate === gate
    ? openEscalation(session)
    : undefined
}

export function gateIsReady(session: Session | null | undefined, gate: string): boolean {
  return !!session?.gateProtocol?.ready && session.gateProtocol.gate === gate
}

export function isNonLegacy(session: Session | null | undefined): boolean {
  // Readiness controls must follow the mode captured for the live gate; an
  // edit to the mandate takes effect only at the next presentation.
  const captured = session?.gateProtocol?.mode
  if (captured) return captured !== 'legacy'
  return (session?.researchMandate?.autonomy || 'legacy') !== 'legacy'
}

export function escalationMode(session: Session | null | undefined): string {
  return session?.gateProtocol?.mode || session?.escalations?.find(
    row => row.status === 'open',
  )?.mode || 'legacy'
}

export function countdownSecondsFor(
  escalation: EscalationRequest | undefined,
  legacySeconds: number,
): number {
  if (!escalation) return legacySeconds
  if (!escalation.deadlineAt) return -1
  const deadline = new Date(escalation.deadlineAt).getTime()
  if (Number.isNaN(deadline)) return -1
  return Math.max(0, Math.ceil((deadline - Date.now()) / 1000))
}

export function actionSummary(action: Record<string, unknown>): string {
  const kind = typeof action.action === 'string' ? action.action : ''
  if (kind) return kind.replace(/_/g, ' ')
  if (Array.isArray(action.selections)) {
    return `select ${action.selections.length} direction(s)`
  }
  if (Array.isArray(action.pi_selected)) {
    return `select ${action.pi_selected.length} direction(s)`
  }
  if (Array.isArray(action.overrides)) {
    return `confirm ${action.overrides.length} annotation(s)`
  }
  return 'gate decision'
}

export function gateLabel(gate: string): string {
  const labels: Record<string, string> = {
    plan_review: 'Plan review',
    annotation: 'Annotation',
    direction: 'Direction',
    round_acceptance: 'Round acceptance',
    integration: 'Integration',
  }
  return labels[gate] || gate.replace(/_/g, ' ')
}

/**
 * Identity of the plan-gate presentation the user is looking at. The server
 * rejects a missing or stale identity with 409 so an old dialog can never
 * answer a newer presentation.
 */
export function planPresentationIdentity(
  session: Session | null | undefined,
  origin: PlanPresentationOrigin = 'user',
): Record<string, unknown> {
  const protocol = session?.gateProtocol
  return {
    origin,
    ...(protocol?.instanceId
      ? { gate_instance_id: protocol.instanceId }
      : {}),
    ...(protocol?.presentationRevision != null
      ? { presentation_revision: protocol.presentationRevision }
      : {}),
    ...(protocol?.planId ? { plan_id: protocol.planId } : {}),
  }
}

export type PlanPresentationOrigin = 'user' | 'client_countdown'

/**
 * Seconds the browser should display for one gate presentation.
 *
 * The server freezes ``deadline_at`` when it publishes a presentation, so the
 * deadline is authoritative. ``remaining_seconds`` is only a snapshot taken at
 * projection time and a client-side ``round_wait_seconds`` restart is the last
 * resort for an older server that does not publish a deadline yet.
 */
export function protocolCountdownSeconds(
  protocol: Session['gateProtocol'] | null | undefined,
  gate: string,
  legacyFallback: number,
): number {
  if (!protocol || (protocol.gate && normalizeGateKind(protocol.gate) !== normalizeGateKind(gate))) return legacyFallback
  if (protocol.hardWait || protocol.requiresExplicitUser) return -1
  // An offline-expired or unverifiable clock is a manual decision now: no
  // client timer may submit for the user.
  if (protocol.timingSource) return -1
  if (protocol.deadlineAt) {
    const deadline = new Date(protocol.deadlineAt).getTime()
    if (!Number.isNaN(deadline)) {
      return Math.max(0, Math.ceil((deadline - Date.now()) / 1000))
    }
  }
  if (protocol.remainingSeconds != null) return protocol.remainingSeconds
  if (protocol.waitSeconds != null) return protocol.waitSeconds
  return legacyFallback
}

/**
 * Normalize a UI gate name (``direction_selection``) and the gate name the
 * server publishes on the presentation (``direction``) to one comparison key.
 */
const GATE_KIND_ALIASES: Record<string, string> = {
  direction_selection: 'direction',
  integration_selection: 'integration',
  round_wait: 'round_acceptance',
  annotation_confirmation: 'annotation',
}

function normalizeGateKind(gate: string): string {
  return GATE_KIND_ALIASES[gate] ?? gate
}

/** True when the server paused the session or this gate presentation. */
export function sessionGatePaused(
  session: Session | null | undefined,
  protocol: Session['gateProtocol'] | null | undefined,
): boolean {
  return session?.status === 'paused' || Boolean(protocol?.paused)
}

export function gatePresentationIdentity(
  session: Session | null | undefined,
  gate: string,
): Record<string, unknown> {
  const protocol = session?.gateProtocol
  if (!protocol || (protocol.gate && protocol.gate !== gate)) {
    return { origin: 'user' }
  }
  return planPresentationIdentity(session)
}

export function escalationRequiresExplicitUser(
  escalation: EscalationRequest | undefined,
): boolean {
  if (!escalation) return false
  return Boolean(escalation.reasons?.some(reason => reason.requiresHuman))
    || escalation.category === 'hard'
    || escalation.category === 'authority'
    || Boolean(escalation.hardTrigger)
}
