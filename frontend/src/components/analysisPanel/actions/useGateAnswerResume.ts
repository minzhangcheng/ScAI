import { useCallback, useEffect, useRef, useState } from 'react'

import { useAppStore, type Session } from '../../../stores/appStore'
import { chatOwnerKey } from '../../../utils/chatOwnership'
import {
  answerReceiptFromProtocol,
  receiptKey,
  resumeExpectation,
  type GateAnswerReceipt,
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
  retryAnswerResume: () => void
}

/**
 * Drive the single resume a saved-but-unapplied gate answer needs.
 *
 * A page reload can land between "the answer is durably received" and "a
 * workflow consumes it". The protocol carries the receipt identity; this hook
 * calls ``/resume`` at most once automatically for that exact receipt, and
 * leaves a manual retry available. It never re-submits the answer itself.
 */
export function useGateAnswerResume({
  currentSession,
  resumeAnalysis,
}: GateAnswerResumeOptions): GateAnswerResumeState {
  const receipt = answerReceiptFromProtocol(currentSession?.gateProtocol)
  const key = receipt ? receiptKey(currentSession, receipt) : null
  const ownerKey = chatOwnerKey(
    currentSession?.id, currentSession?.restoreBranchId,
  )
  const [pendingKey, setPendingKey] = useState<string | null>(null)
  const [failedKey, setFailedKey] = useState<string | null>(null)
  const attemptedKeyRef = useRef<string | null>(null)
  const resumeRef = useRef(resumeAnalysis)
  resumeRef.current = resumeAnalysis
  const receiptRef = useRef<GateAnswerReceipt | null>(receipt)
  receiptRef.current = receipt
  const ownerRef = useRef(ownerKey)
  ownerRef.current = ownerKey

  const start = useCallback((targetKey: string, targetReceipt: GateAnswerReceipt, retry = false) => {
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
      || Promise.resolve().then(() => resume(resumeExpectation(targetReceipt)))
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
    if (!key || !receipt) {
      setPendingKey(null)
      return
    }
    // A live workflow consumes a received answer itself; only a receipt with
    // no consumer needs this page to start one.
    if (!receipt.resumeRequired) return
    if (attemptedKeyRef.current === key) return
    if (currentSession?.status === 'running' || currentSession?.status === 'paused') return
    attemptedKeyRef.current = key
    start(key, receipt)
  }, [key, ownerKey, currentSession?.status, receipt, start])

  const retryAnswerResume = useCallback(() => {
    const targetReceipt = receiptRef.current
    const targetKey = targetReceipt
      ? receiptKey(useAppStore.getState().currentSession, targetReceipt)
      : null
    if (!targetReceipt || !targetKey) return
    attemptedKeyRef.current = targetKey
    start(targetKey, targetReceipt, true)
  }, [start])

  return {
    answerReceived: Boolean(receipt),
    answerResumePending: Boolean(key && pendingKey === key),
    answerResumeFailed: Boolean(key && failedKey === key),
    answerResumeAttempted: Boolean(key && attemptedKeyRef.current === key),
    retryAnswerResume,
  }
}
