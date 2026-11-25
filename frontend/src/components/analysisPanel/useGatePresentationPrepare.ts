import { useCallback, useEffect, useRef, useState } from 'react'

import { apiFetch } from '../../hooks/useApi'
import { useAppStore, type Session } from '../../stores/appStore'
import { chatOwnerKey } from '../../utils/chatOwnership'
import {
  isAnswerReceived,
  prepareResponseIsStale,
  preparedPresentationFromResponse,
  presentationIdentityFromProtocol,
  presentationIdentityKey,
  protocolFromPrepareResponse,
  type PreparedGatePresentation,
  type PreparedPlanReviewData,
} from '../../utils/gatePresentation'

export type GatePresentationPrepareStatus =
  | 'idle'
  | 'preparing'
  | 'pending'
  | 'ready'
  | 'failed'

const MAX_PREPARE_ATTEMPTS = 10
const MIN_RETRY_MS = 25
const MAX_RETRY_MS = 2000
const DEFAULT_RETRY_MS = 250

interface UseGatePresentationPrepareOptions {
  session: Session | null
  enabled: boolean
  /** The dialog has no authoritative content for the current presentation. */
  needsContent: boolean
}

export interface GatePresentationPrepareState {
  status: GatePresentationPrepareStatus
  prepared: PreparedGatePresentation | null
  /** Prepared material proven to belong to the current presentation. */
  data: PreparedPlanReviewData | null
  retry: () => void
}

/**
 * Prepare (or re-prepare) the native gate presentation the page is showing.
 *
 * The server owns presentation identity; this hook only asks it to publish the
 * current one and adopts the answer when it is not demonstrably older than the
 * state the page already has. A not-yet-published presentation is retried a
 * bounded number of times instead of being treated as ready.
 */
export function useGatePresentationPrepare({
  session,
  enabled,
  needsContent,
}: UseGatePresentationPrepareOptions): GatePresentationPrepareState {
  const protocol = session?.gateProtocol
  const answerReceived = isAnswerReceived(protocol)
  const shouldPrepare = Boolean(session)
    && enabled
    && session?.planFormat !== 'structured'
    && !answerReceived
    && (needsContent || !protocol?.presentationReady)
  const gateKey = presentationIdentityKey(
    presentationIdentityFromProtocol(protocol),
  )
  const sessionId = session?.id ?? ''
  const startKey = `${sessionId}:${gateKey}:${needsContent ? 1 : 0}:${answerReceived ? 1 : 0}`

  const [status, setStatus] = useState<GatePresentationPrepareStatus>('idle')
  const [prepared, setPrepared] = useState<PreparedGatePresentation | null>(null)
  const attemptsRef = useRef(0)
  const timerRef = useRef<ReturnType<typeof setTimeout> | null>(null)
  const inFlightKeyRef = useRef<string | null>(null)
  const startedKeyRef = useRef<string | null>(null)
  const acceptedKeysRef = useRef<Set<string>>(new Set())
  const sessionRef = useRef<Session | null>(session)
  sessionRef.current = session
  const enabledRef = useRef(enabled)
  enabledRef.current = enabled
  const shouldPrepareRef = useRef(shouldPrepare)
  shouldPrepareRef.current = shouldPrepare
  const needsContentRef = useRef(needsContent)
  needsContentRef.current = needsContent
  const startKeyRef = useRef(startKey)
  startKeyRef.current = startKey

  const runRef = useRef<() => Promise<void>>(async () => {})

  const clearTimer = useCallback(() => {
    if (timerRef.current != null) {
      clearTimeout(timerRef.current)
      timerRef.current = null
    }
  }, [])

  const scheduleRetry = useCallback((delayMs: number) => {
    clearTimer()
    timerRef.current = setTimeout(() => {
      timerRef.current = null
      void runRef.current()
    }, delayMs)
  }, [clearTimer])

  const run = useCallback(async () => {
    const currentSession = sessionRef.current
    const requestKey = startKeyRef.current
    if (!currentSession || !enabledRef.current) return
    if (inFlightKeyRef.current === requestKey) return
    if (attemptsRef.current >= MAX_PREPARE_ATTEMPTS) {
      setStatus('failed')
      return
    }
    const ownerKey = chatOwnerKey(
      currentSession.id, currentSession.restoreBranchId,
    )
    const versionAtRequest = useAppStore.getState().stateVersion
    inFlightKeyRef.current = requestKey
    setStatus(attemptsRef.current === 0 ? 'preparing' : 'pending')
    try {
      const response = await apiFetch<any>(
        `/session/${currentSession.id}/gate-presentation/prepare`,
        { method: 'POST' },
      )
      if (inFlightKeyRef.current !== requestKey) return
      const active = useAppStore.getState().currentSession
      if (
        !active
        || chatOwnerKey(active.id, active.restoreBranchId) !== ownerKey
        || active.id !== currentSession.id
        || startKeyRef.current !== requestKey
      ) return

      const responseData = response?.data
      if ((!responseData || typeof responseData !== 'object') && !needsContentRef.current) {
        // A 200 without a body carries no "not ready" signal. Older servers
        // answered this way and the page treated the presentation as ready;
        // an actually stale answer still gets a 409 and a refresh.
        attemptsRef.current = 0
        acceptedKeysRef.current.add(
          `${active.id}:${presentationIdentityKey(
            presentationIdentityFromProtocol(active.gateProtocol),
          )}`,
        )
        setStatus('ready')
        return
      }
      const data: Record<string, unknown> = responseData && typeof responseData === 'object'
        ? responseData : {}
      const currentVersion = useAppStore.getState().stateVersion
      if (prepareResponseIsStale(data, {
        stateVersionAtRequest: versionAtRequest,
        currentStateVersion: currentVersion,
        session: active,
        currentProtocol: active.gateProtocol,
      })) {
        // A newer state won the race. Never adopt this older response; ask
        // again for the presentation that state belongs to.
        attemptsRef.current += 1
        if (attemptsRef.current >= MAX_PREPARE_ATTEMPTS) {
          setStatus('failed')
          return
        }
        setStatus('pending')
        scheduleRetry(DEFAULT_RETRY_MS)
        return
      }

      const currentProtocol = active.gateProtocol ?? null
      const parsed = preparedPresentationFromResponse(
        data, active, currentProtocol,
      )
      if (parsed.answerState === 'answer_received' || parsed.resumeRequired) {
        // The answer is already durable. Project the receipt (including the
        // canonical ``pending_answer`` client request id) so the page's
        // resume hook can start exactly one consumer and show the received
        // state; never publish a new revision for it.
        const nextProtocol = protocolFromPrepareResponse(data, currentProtocol)
        const store = useAppStore.getState()
        if (nextProtocol) store.updateSession({ gateProtocol: nextProtocol })
        const nextVersion = parsed.stateVersion ?? currentVersion
        store.setStateVersion(Math.max(currentVersion, nextVersion))
        acceptedKeysRef.current.add(
          `${active.id}:${presentationIdentityKey(parsed.identity)}`,
        )
        attemptsRef.current = 0
        setPrepared(parsed)
        setStatus('ready')
        return
      }
      if (parsed.pending || (needsContentRef.current && !parsed.data)) {
        attemptsRef.current += 1
        if (attemptsRef.current >= MAX_PREPARE_ATTEMPTS) {
          setStatus('failed')
          return
        }
        const retryAfter = Math.max(
          MIN_RETRY_MS,
          Math.min(MAX_RETRY_MS, parsed.retryAfterMs ?? DEFAULT_RETRY_MS),
        )
        setStatus(attemptsRef.current === 1 ? 'preparing' : 'pending')
        scheduleRetry(retryAfter)
        return
      }

      const nextProtocol = protocolFromPrepareResponse(data, currentProtocol)
      const store = useAppStore.getState()
      if (nextProtocol) {
        store.updateSession({ gateProtocol: nextProtocol })
      }
      if (parsed.stateVersion != null) {
        store.setStateVersion(Math.max(currentVersion, parsed.stateVersion))
      }
      const effectiveProtocol = nextProtocol
        ?? useAppStore.getState().currentSession?.gateProtocol
        ?? null
      acceptedKeysRef.current.add(
        `${active.id}:${presentationIdentityKey(
          presentationIdentityFromProtocol(effectiveProtocol),
        )}`,
      )
      attemptsRef.current = 0
      setPrepared({
        ...parsed,
        data: parsed.data ?? null,
      })
      setStatus('ready')
    } catch {
      if (inFlightKeyRef.current !== requestKey) return
      attemptsRef.current += 1
      if (attemptsRef.current >= MAX_PREPARE_ATTEMPTS) {
        setStatus('failed')
        return
      }
      setStatus(attemptsRef.current === 1 ? 'preparing' : 'pending')
      scheduleRetry(Math.min(
        MAX_RETRY_MS,
        DEFAULT_RETRY_MS * attemptsRef.current,
      ))
    } finally {
      if (inFlightKeyRef.current === requestKey) {
        inFlightKeyRef.current = null
      }
    }
  }, [scheduleRetry])
  runRef.current = run

  useEffect(() => {
    clearTimer()
    inFlightKeyRef.current = null
    if (!enabled) {
      startedKeyRef.current = null
      attemptsRef.current = 0
      acceptedKeysRef.current.clear()
      setPrepared(null)
      setStatus('idle')
      return clearTimer
    }
    if (acceptedKeysRef.current.has(`${sessionId}:${gateKey}`)) {
      setStatus('ready')
      return clearTimer
    }
    if (startedKeyRef.current === startKey) return clearTimer
    startedKeyRef.current = startKey
    attemptsRef.current = 0
    // Keep the body already fetched for a receipt: the page still shows the
    // received answer while a consumer applies it.
    if (!isAnswerReceived(
      useAppStore.getState().currentSession?.gateProtocol,
    )) setPrepared(null)
    if (!shouldPrepareRef.current) {
      setStatus('idle')
      return clearTimer
    }
    setStatus('preparing')
    void runRef.current()
    return clearTimer
  }, [clearTimer, enabled, startKey])

  const retry = useCallback(() => {
    if (!enabledRef.current) return
    attemptsRef.current = 0
    startedKeyRef.current = startKeyRef.current
    setStatus('preparing')
    void runRef.current()
  }, [])

  const accepted = prepared
    && sameCurrent(session, prepared)
    ? prepared
    : null

  return {
    status,
    prepared: accepted,
    data: accepted?.data ?? null,
    retry,
  }
}

function sameCurrent(
  session: Session | null,
  prepared: PreparedGatePresentation,
): boolean {
  const protocol = session?.gateProtocol
  if (!protocol) return true
  const current = presentationIdentityFromProtocol(protocol)
  if (
    current.instanceId && prepared.identity.instanceId
    && current.instanceId !== prepared.identity.instanceId
  ) return false
  if (
    current.presentationRevision != null
    && prepared.identity.presentationRevision != null
    && current.presentationRevision !== prepared.identity.presentationRevision
  ) return false
  if (
    current.planId && prepared.identity.planId
    && current.planId !== prepared.identity.planId
  ) return false
  return true
}
