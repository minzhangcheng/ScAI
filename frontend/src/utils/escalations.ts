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
): Record<string, unknown> {
  const protocol = session?.gateProtocol
  return {
    origin: 'user',
    ...(protocol?.instanceId
      ? { gate_instance_id: protocol.instanceId }
      : {}),
    ...(protocol?.presentationRevision != null
      ? { presentation_revision: protocol.presentationRevision }
      : {}),
    ...(protocol?.planId ? { plan_id: protocol.planId } : {}),
  }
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
  return escalation.category === 'hard'
    || escalation.category === 'authority'
    || Boolean(escalation.hardTrigger)
}
