import { useAppStore, type Message, type Session } from '../stores/appStore'
import type { GateProtocol } from '../stores/domain'
import type { RawEscalationRequest, RawGateProtocol } from '../types'
import { transformEscalation, transformGateProtocol } from './transformLoadResponse'

const EMPTY_PROTOCOL: GateProtocol = {
  gate: null,
  instanceId: null,
  mode: null,
  ready: false,
  questionRevision: null,
}

/**
 * Merge the gate snapshot carried by a gate message into the live session.
 *
 * The plan_review / annotation / direction / integration messages are sent
 * *before* the matching state_sync. When the socket reconnects or the sync is
 * delayed the dialog would otherwise open with a stale session: no hard-wait
 * flag (so Skip stays visible and Approve needs no confirmation), no gate
 * instance / presentation revision (so the answer is rejected as stale), and a
 * timer that restarts from a full wait instead of the published deadline.
 *
 * The message payload is authoritative for the presentation it announces, but
 * an older message must never overwrite a newer presentation the user is
 * already looking at, and a successful answer must not resurrect a closed gate.
 */
export function mergeGateSnapshotFromMessage(message: Message): void {
  const content = message.content as Record<string, unknown> | undefined
  if (!content || typeof content !== 'object') return
  const store = useAppStore.getState()
  const session = store.currentSession
  if (!session?.id) return

  const base = session.gateProtocol
  let nextProtocol: GateProtocol | undefined

  const nested = content.gate_protocol
  if (nested && typeof nested === 'object') {
    const raw = nested as Record<string, unknown>
    const rawRevision = typeof raw.presentation_revision === 'number'
      ? raw.presentation_revision : null
    const baseRevision = nextProtocol?.presentationRevision
      ?? base?.presentationRevision ?? null
    const stale = rawRevision != null && baseRevision != null
      && rawRevision < baseRevision
    if (!stale) {
      const transformed = transformGateProtocol(raw as unknown as RawGateProtocol)
      if (transformed) {
        nextProtocol = {
          ...EMPTY_PROTOCOL,
          ...(base ?? {}),
          ...transformed,
        }
      }
    }
  }

  if (message.type === 'plan_review') {
    const flat: Partial<GateProtocol> | null = planProtocolFromMessage(content)
    if (flat) {
      const flatRevision = flat.presentationRevision ?? null
      const baseRevision = nextProtocol?.presentationRevision
        ?? base?.presentationRevision ?? null
      const stale = flatRevision != null && baseRevision != null
        && flatRevision < baseRevision
      if (!stale) {
        const merged: GateProtocol = {
          ...EMPTY_PROTOCOL,
          ...(base ?? {}),
          ...(nextProtocol ?? {}),
          ...flat,
        }
        const remaining = remainingFromDeadline(flat.deadlineAt)
        if (remaining != null) merged.remainingSeconds = remaining
        nextProtocol = merged
      }
    }
  }

  const updates: Partial<Session> = {}
  if (nextProtocol) updates.gateProtocol = nextProtocol

  const escalation = content.escalation
  if (escalation && typeof escalation === 'object' && (escalation as Record<string, unknown>).id) {
    try {
      const row = transformEscalation(escalation as unknown as RawEscalationRequest)
      const existing = session.escalations || []
      const index = existing.findIndex(item => item.id === row.id)
      updates.escalations = index >= 0
        ? existing.map(item => (item.id === row.id ? { ...item, ...row } : item))
        : [...existing, row]
    } catch {
      // A malformed snapshot must not break message delivery; the next
      // state_sync still carries the authoritative row.
    }
  }

  if (Object.keys(updates).length > 0) store.updateSession(updates)
}

function planProtocolFromMessage(
  content: Record<string, unknown>,
): Partial<GateProtocol> | null {
  const hasIdentity = content.gate_instance_id != null
    || content.presentation_revision != null
    || content.hard_wait != null
    || content.deadline_at != null
    || content.plan_id != null
  if (!hasIdentity) return null
  // Only copy fields the message actually carries: a flat message without a
  // hard-wait flag must not overwrite the published gate_protocol's hardWait.
  const flat: Partial<GateProtocol> = { gate: 'plan_review' }
  if (content.gate_instance_id !== undefined) {
    flat.instanceId = (content.gate_instance_id as string | null) ?? null
  }
  if (typeof content.presentation_revision === 'number') {
    flat.presentationRevision = content.presentation_revision
  }
  if (content.plan_id !== undefined) {
    flat.planId = (content.plan_id as string | null) ?? null
  }
  if (typeof content.wait_seconds === 'number') {
    flat.waitSeconds = content.wait_seconds
  }
  if (content.deadline_at !== undefined) {
    flat.deadlineAt = (content.deadline_at as string | null) ?? null
  }
  if (content.hard_wait !== undefined) {
    flat.hardWait = Boolean(content.hard_wait)
  }
  if (content.hard_wait_reason !== undefined) {
    flat.hardWaitReason = (content.hard_wait_reason as string | null) ?? null
  }
  if (content.requires_explicit_user !== undefined) {
    flat.requiresExplicitUser = Boolean(content.requires_explicit_user)
  }
  return flat
}

function remainingFromDeadline(deadlineAt: string | null | undefined): number | null {
  if (!deadlineAt) return null
  const deadline = new Date(deadlineAt).getTime()
  if (Number.isNaN(deadline)) return null
  return Math.max(0, Math.ceil((deadline - Date.now()) / 1000))
}
