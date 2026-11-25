import { useCallback, useEffect, useRef, useState } from 'react'

import { useAppStore, type Session } from '../../../stores/appStore'
import { chatOwnerKey } from '../../../utils/chatOwnership'
import {
  answerReceiptFromProtocol,
  receiptKey,
  resumeExpectation,
  type ResumeExpectation,
} from '../../../utils/gatePresentation'

interface GateAnswerResumeOptions {
  currentSession: Session | null
  resumeAnalysis: (expected?: ResumeExpectation) => Promise<void>
}

/**
 * Receipts whose single automatic consumer was already started. Keeping this
 * outside the component dedupes an in-app remount (the submit path projects
 * the same receipt into the store), while a real page reload starts with an
 * empty set and still performs the one resume the durable receipt needs.
 * Selecting no session resets the memory.
 */
const resumeAttempts = new Map<string, Promise<void>>()
useAppStore.subscribe(state => {
  if (!state.currentSession) resumeAttempts.clear()
})

export interface GateAnswerResumeState {
  /** A durable answer is waiting for a workflow to consume it. */
  answerReceived: boolean
  answerResumePending: boolean
  answerResumeFailed: boolean
  /** The automatic resume for this receipt has already been started once. */
  answerResumeAttempted: boolean
  /** A retired supplementary request has no consumer (§7.2.4). */
  supplementaryResumeRequired: boolean
  retryAnswerResume: () => void
}

interface ResumeWork {
  key: string
  expectation: ResumeExpectation
}

/**
 * The supplementary owner the server projected (§7.2.4).
 *
 * A retired supplementary request is work that needs resuming in exactly the
 * same sense a received answer is: no consumer exists until the page starts
 * one. The identity is (gate, instance, revision, reason, target id), so the
 * same request never starts twice, while a different one still does.
 */
function supplementaryResumeWork(protocol: any): ResumeWork | null {
  if (!protocol || protocol.resumeRequired !== true) return null
  const target = protocol.resumeTarget
  if (!target || target.kind !== 'supplementary') return null
  const requestId = typeof target.request_id === 'string' ? target.request_id : ''
  const reason = typeof protocol.resumeReason === 'string' ? protocol.resumeReason : ''
  if (!requestId || !reason.startsWith('supplementary_')) return null
  const gate = protocol.gate ?? null
  const instanceId = protocol.instanceId ?? protocol.instance_id ?? null
  const revision = protocol.presentationRevision
    ?? protocol.presentation_revision ?? null
  return {
    key: [
      'supplementary', gate ?? '', instanceId ?? '', revision ?? '',
      reason, requestId,
    ].join('|'),
    expectation: {
      gate: gate ?? undefined,
      gateInstanceId: instanceId ?? undefined,
      presentationRevision: revision ?? null,
      supplementaryRequestId: requestId,
      lineageId: protocol.lineageId ?? protocol.lineage_id ?? undefined,
    } as unknown as ResumeExpectation,
  }
}

/**
 * Drive the single resume one piece of durable gate work needs.
 *
 * A page reload can land between "the work is durable" and "a workflow
 * consumes it". The protocol carries the owner — an answer receipt, or the
 * supplementary request that retired the display. This hook calls ``/resume``
 * at most once automatically for that exact owner, leaves a manual retry
 * available, and never re-submits the answer itself.
 */
export function useGateAnswerResume({
  currentSession,
  resumeAnalysis,
}: GateAnswerResumeOptions): GateAnswerResumeState {
  // The protocol may also carry the supplementary resume projection (§7.2.4);
  // it is read defensively so an older payload simply projects nothing.
  const protocol: any = currentSession?.gateProtocol
  const receipt = answerReceiptFromProtocol(protocol)
  const supplementary = supplementaryResumeWork(protocol)
  const receiptWork: ResumeWork | null = receipt && receipt.resumeRequired
    ? { key: receiptKey(currentSession, receipt), expectation: resumeExpectation(receipt) }
    : null
  const work = supplementary ?? receiptWork
  const key = work?.key ?? null
  const ownerKey = chatOwnerKey(
    currentSession?.id, currentSession?.restoreBranchId,
  )
  const [pendingKey, setPendingKey] = useState<string | null>(null)
  const [failedKey, setFailedKey] = useState<string | null>(null)
  const attemptedKeyRef = useRef<string | null>(null)
  const resumeRef = useRef(resumeAnalysis)
  resumeRef.current = resumeAnalysis
  const workRef = useRef<ResumeWork | null>(work)
  workRef.current = work
  const ownerRef = useRef(ownerKey)
  ownerRef.current = ownerKey

  const start = useCallback((targetKey: string, target: ResumeWork, retry = false) => {
    const sessionAtStart = useAppStore.getState().currentSession
    if (!sessionAtStart) return
    if (sessionAtStart.status === 'running' || sessionAtStart.status === 'paused') return
    const startOwner = chatOwnerKey(
      sessionAtStart.id, sessionAtStart.restoreBranchId,
    )
    setPendingKey(targetKey)
    setFailedKey(previous => (previous === targetKey ? null : previous))
    const resume = resumeRef.current
    const attempt = (!retry && resumeAttempts.get(targetKey))
      || Promise.resolve().then(() => resume(target.expectation))
    resumeAttempts.set(targetKey, attempt)
    void attempt
      .then(() => {
        const active = useAppStore.getState().currentSession
        if (
          chatOwnerKey(active?.id, active?.restoreBranchId) !== startOwner
          || ownerRef.current !== startOwner
        ) return
        setPendingKey(previous => (previous === targetKey ? null : previous))
      })
      .catch(() => {
        const active = useAppStore.getState().currentSession
        if (
          chatOwnerKey(active?.id, active?.restoreBranchId) !== startOwner
          || ownerRef.current !== startOwner
        ) return
        setPendingKey(previous => (previous === targetKey ? null : previous))
        setFailedKey(targetKey)
      })
  }, [])

  useEffect(() => {
    if (!key || !work) {
      setPendingKey(null)
      return
    }
    // A live workflow consumes its own work; only work with no consumer needs
    // this page to start one.
    if (attemptedKeyRef.current === key) return
    if (currentSession?.status === 'running' || currentSession?.status === 'paused') return
    attemptedKeyRef.current = key
    start(key, work)
  }, [key, ownerKey, currentSession?.status, work, start])

  const retryAnswerResume = useCallback(() => {
    const target = workRef.current
    if (!target) return
    attemptedKeyRef.current = target.key
    start(target.key, target, true)
  }, [start])

  return {
    answerReceived: Boolean(receipt) || Boolean(supplementary),
    answerResumePending: Boolean(key && pendingKey === key),
    answerResumeFailed: Boolean(key && failedKey === key),
    answerResumeAttempted: Boolean(key && attemptedKeyRef.current === key),
    supplementaryResumeRequired: Boolean(supplementary),
    retryAnswerResume,
  }
}
