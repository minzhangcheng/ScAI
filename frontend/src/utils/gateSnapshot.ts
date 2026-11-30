import { useAppStore, type Message, type Session } from '../stores/appStore'
import type { GateProtocol } from '../stores/domain'
import type { RawEscalationRequest, RawGateProtocol, RawBlockingReason } from '../types'
import { transformEscalation, transformGateProtocol, transformBlockingReasons, normalizeTimingSource } from './transformLoadResponse'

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
  const storeVersion = typeof store.stateVersion === 'number'
    ? store.stateVersion
    : null
  const sessionLineage = session.restoreBranchId || 'main'
  // Both the message envelope and a nested gate protocol can carry the
  // ``state_version``. The older of the two values is the only version this
  // message can prove: a newer nested protocol inside an older envelope (or
  // the reverse) is inconsistent and must not replace what the page knows.
  const messageVersion = envelopeStateVersion(content)
  let nextProtocol: GateProtocol | undefined
  let sawPresentation = false
  let presentationAccepted = false

  const nested = content.gate_protocol
  if (nested && typeof nested === 'object') {
    sawPresentation = true
    const raw = { ...content, ...(nested as Record<string, unknown>) }
    if (!presentationIsStale(
      raw, base, storeVersion, sessionLineage, messageVersion,
    )) {
      const transformed = transformGateProtocol(raw as unknown as RawGateProtocol)
      if (transformed) {
        nextProtocol = {
          ...EMPTY_PROTOCOL,
          ...(base ?? {}),
          ...transformed,
        }
        presentationAccepted = true
      }
    }
  }

  if (message.type === 'plan_review') {
    const flat: Partial<GateProtocol> | null = planProtocolFromMessage(content)
    if (flat) {
      sawPresentation = true
      if (!presentationIsStale(
        content,
        nextProtocol ?? base,
        storeVersion,
        sessionLineage,
        messageVersion,
      )) {
        const merged: GateProtocol = {
          ...EMPTY_PROTOCOL,
          ...(base ?? {}),
          ...(nextProtocol ?? {}),
          ...flat,
        }
        const remaining = remainingFromDeadline(flat.deadlineAt)
        if (remaining != null) merged.remainingSeconds = remaining
        nextProtocol = merged
        presentationAccepted = true
      }
    }
  }

  const updates: Partial<Session> = {}
  if (nextProtocol) updates.gateProtocol = nextProtocol

  const escalation = content.escalation
  // An escalation row is part of the presentation it arrived with. When the
  // message is demonstrably older than the one on screen, its row must not
  // replace the current gate's row either.
  if (
    (!sawPresentation || presentationAccepted)
    && escalation && typeof escalation === 'object'
    && (escalation as Record<string, unknown>).id
  ) {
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
  // The gate kind comes from the backend: a plan revision is published on the
  // same flat message type and must not be relabelled as an initial review.
  const gateKind = typeof content.gate === 'string' && content.gate
    ? content.gate
    : 'plan_review'
  const flat: Partial<GateProtocol> = { gate: gateKind }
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
  if (Array.isArray(content.reasons)) flat.reasons = transformBlockingReasons(content.reasons as RawBlockingReason[])
  if (content.trigger_code !== undefined) {
    flat.triggerCode = (content.trigger_code as string | null) ?? null
  }
  if (content.trigger_detail !== undefined) {
    flat.triggerDetail = (content.trigger_detail as string | null) ?? null
  }
  if (content.trigger_input_digest !== undefined) {
    flat.triggerInputDigest = (content.trigger_input_digest as string | null) ?? null
  }
  if (Array.isArray(content.sample_conflicts)) {
    flat.sampleConflicts = content.sample_conflicts as Array<Record<string, unknown>>
  }
  if (content.answer_state !== undefined) {
    flat.answerState = (content.answer_state as string | null) ?? null
  }
  if (content.resume_required !== undefined) {
    flat.resumeRequired = Boolean(content.resume_required)
  }
  if (content.client_request_id !== undefined) {
    flat.clientRequestId = (content.client_request_id as string | null) ?? null
  }
  if (content.lineage_id !== undefined) {
    flat.lineageId = (content.lineage_id as string | null) ?? null
  }
  if (typeof content.state_version === 'number') {
    flat.stateVersion = content.state_version
  }
  if (content.presentation_ready !== undefined) {
    flat.presentationReady = Boolean(content.presentation_ready)
  }
  if (content.paused !== undefined) {
    flat.paused = Boolean(content.paused)
  }
  if (content.remaining_seconds !== undefined) {
    flat.remainingSeconds = typeof content.remaining_seconds === 'number'
      ? content.remaining_seconds
      : null
  }
  if (content.timing_source !== undefined) {
    flat.timingSource = normalizeTimingSource(content.timing_source)
  }
  return flat
}

function numberOrNull(value: unknown): number | null {
  return typeof value === 'number' && Number.isFinite(value) ? value : null
}

/**
 * The version a message can prove, considering both its envelope and a
 * nested ``gate_protocol``. Disagreeing envelopes are only as new as their
 * oldest stamp.
 */
function envelopeStateVersion(content: Record<string, unknown>): number | null {
  const versions: number[] = []
  const outer = numberOrNull(content.state_version)
  if (outer != null) versions.push(outer)
  const nested = content.gate_protocol
  if (nested && typeof nested === 'object') {
    const inner = numberOrNull(
      (nested as Record<string, unknown>).state_version,
    )
    if (inner != null) versions.push(inner)
  }
  return versions.length > 0 ? Math.min(...versions) : null
}

/**
 * A message presentation is stale when it is demonstrably older than what the
 * page already knows: an explicitly lower ``state_version``, a different
 * lineage, or a lower revision on the *same* gate instance. A different
 * instance alone proves nothing because every new instance restarts its
 * revision count at 1.
 *
 * ``knownVersion`` also covers the version of the presentation currently in
 * the store, not just the top-level ``stateVersion`` reported by the last
 * state sync. A message without any version cannot prove it is newer than a
 * presentation whose version is known; it is only allowed through when it
 * re-sends the very same instance at an equal-or-newer revision.
 */
function presentationIsStale(
  raw: Record<string, unknown>,
  base: GateProtocol | null | undefined,
  storeVersion: number | null,
  sessionLineage: string,
  envelopeVersion?: number | null,
): boolean {
  const messageVersion = envelopeVersion !== undefined
    ? envelopeVersion
    : numberOrNull(raw.state_version)
  const knownVersion = Math.max(
    storeVersion ?? -1,
    base?.stateVersion ?? -1,
  )
  if (messageVersion != null && knownVersion >= 0
    && messageVersion < knownVersion) return true
  const messageLineage = typeof raw.lineage_id === 'string' ? raw.lineage_id : null
  if (messageLineage && messageLineage !== sessionLineage) return true
  const rawInstance = typeof raw.instance_id === 'string'
    ? raw.instance_id
    : typeof raw.gate_instance_id === 'string' ? raw.gate_instance_id : null
  const baseInstance = base?.instanceId ?? null
  const sameInstance = Boolean(
    rawInstance && baseInstance && rawInstance === baseInstance,
  )
  const rawRevision = numberOrNull(raw.presentation_revision)
  const baseRevision = base?.presentationRevision ?? null
  if (sameInstance) {
    return rawRevision != null && baseRevision != null
      && rawRevision < baseRevision
  }
  if (messageVersion == null && base?.stateVersion != null) {
    // Legacy messages carry no version. They may still re-send the very same
    // instance at its current revision, but they cannot supersede a newer
    // presentation the page already knows.
    return !(sameInstance
      && (rawRevision == null || baseRevision == null
        || rawRevision >= baseRevision))
  }
  // Messages from an upgraded server always carry ``state_version``; only
  // legacy messages without one fall back to the old cross-instance revision
  // guard. That guard is what mislabelled every fresh instance (revision 1)
  // as older than the presentation it replaced.
  if (messageVersion == null && rawInstance && baseInstance) {
    return rawRevision != null && baseRevision != null
      && rawRevision < baseRevision
  }
  return false
}

function remainingFromDeadline(deadlineAt: string | null | undefined): number | null {
  if (!deadlineAt) return null
  const deadline = new Date(deadlineAt).getTime()
  if (Number.isNaN(deadline)) return null
  return Math.max(0, Math.ceil((deadline - Date.now()) / 1000))
}
