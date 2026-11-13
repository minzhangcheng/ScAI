import { useEffect, useRef, useState } from 'react'

import type { Session } from '../../stores/domain'
import { openEscalation } from '../../utils/escalations'
import { EscalationBanner } from './EscalationBanner'

interface Props {
  session: Session | null
  language?: 'en' | 'zh'
  onAnswer: (action: Record<string, unknown>) => Promise<void>
  onTextAnswer?: (text: string) => Promise<void>
  onReview: (gate: string) => void
}

export function NeedsDecisionPanel({
  session, language = 'en', onAnswer, onTextAnswer, onReview,
}: Props) {
  const escalation = openEscalation(session)
  const owner = `${session?.id}:${session?.restoreBranchId}:${escalation?.id}:${escalation?.questionRevision}`
  const ownerRef = useRef(owner)
  ownerRef.current = owner
  const pendingRef = useRef<object | null>(null)
  const [text, setText] = useState('')
  const [sending, setSending] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [now, setNow] = useState(() => Date.now())
  useEffect(() => {
    pendingRef.current = null
    setText('')
    setError(null)
    setSending(false)
    setNow(Date.now())
  }, [owner])
  useEffect(() => {
    if (!escalation?.deadlineAt) return
    const timer = setInterval(() => setNow(Date.now()), 1000)
    return () => clearInterval(timer)
  }, [escalation?.id, escalation?.deadlineAt])
  if (!escalation) return null
  const isBatchReview = escalation.context === 'batch_review'
  const isMidBatch = escalation.context === 'mid_batch'
  const isHostQuestion = escalation.context === 'gate'
    && ['run_budget', 'integration_conclusion_readiness'].includes(
      escalation.subcontext || '',
    )
  const batch = session?.batchReviewPublic
  const midBatch = session?.midBatchPublic
  const ready = isBatchReview
    ? Boolean(
        batch?.ready
        && batch.escalationId === escalation.id
        && batch.dispatchId === escalation.dispatchId
        && batch.reviewId === escalation.reviewId
      )
    : isMidBatch
      ? Boolean(
          midBatch?.ready
          && midBatch.escalationId === escalation.id
          && midBatch.dispatchId === escalation.dispatchId
          && midBatch.questionRevision === escalation.questionRevision
          && midBatch.status === 'open'
        )
      : isHostQuestion
        ? escalation.status === 'open' && escalation.publicationReady === true
        : Boolean(
            session?.gateProtocol?.ready
            && session.gateProtocol.gate === escalation.gate
            && session.gateProtocol.instanceId === escalation.gateInstanceId
          )
  if (!ready) return null
  const zh = language === 'zh'
  const paused = session?.status === 'paused'
  const deadline = escalation.deadlineAt
    ? new Date(escalation.deadlineAt).getTime()
    : null
  const countdown = deadline == null || Number.isNaN(deadline)
    ? -1
    : Math.max(0, Math.ceil((deadline - now) / 1000))
  const run = async (operation: () => Promise<void>, clearText = false) => {
    if (pendingRef.current) return
    const token = {}
    const capturedOwner = owner
    pendingRef.current = token
    const isCurrent = () => ownerRef.current === capturedOwner && pendingRef.current === token
    setSending(true)
    setError(null)
    try {
      await operation()
      if (clearText && isCurrent()) setText('')
    } catch (reason) {
      if (isCurrent()) setError(reason instanceof Error ? reason.message : String(reason))
    } finally {
      if (isCurrent()) {
        pendingRef.current = null
        setSending(false)
      }
    }
  }
  const sendText = async () => {
    if (!onTextAnswer || !text.trim()) return
    await run(() => onTextAnswer(text.trim()), true)
  }
  return (
    <div className="space-y-2">
      <EscalationBanner
        escalation={escalation}
        language={language}
        countdown={countdown}
      />
      {error && (
        <div role="alert" className="text-xs text-red-600">{error}</div>
      )}
      <div className="flex flex-wrap gap-2">
        {!isBatchReview && !isMidBatch && !isHostQuestion && (
          <button
            className="rounded-lg bg-amber-600 px-3 py-1.5 text-sm font-medium text-white hover:bg-amber-700 disabled:opacity-50"
            onClick={() => escalation.gate && onReview(escalation.gate)}
            disabled={paused || sending}
          >
            {paused
              ? (zh ? '恢复后回答' : 'Resume to answer')
              : (zh ? '查看并回答' : 'Review decision')}
          </button>
        )}
        {!paused && escalation.question.options.map((option, index) => (
          <button
            key={`${index}-${option.label}`}
            className="rounded-lg border border-amber-400 px-3 py-1.5 text-sm text-amber-900 hover:bg-amber-100 dark:text-amber-100 dark:hover:bg-amber-900/40"
            onClick={() => void run(() => onAnswer(option.action))}
            disabled={sending}
          >
            {option.label}
            {escalation.question.recommended === index ? ' ★' : ''}
          </button>
        ))}
      </div>
      {!paused && onTextAnswer && (
        <div className="flex gap-2">
          <input
            className="min-w-0 flex-1 rounded-lg border border-amber-300 bg-white px-3 py-1.5 text-sm dark:bg-surface-800"
            value={text}
            onChange={event => setText(event.target.value)}
            onKeyDown={event => {
              if (event.key === 'Enter') void sendText()
            }}
            placeholder={
              escalation.followupQuestion
                ? (zh ? '回答上面的澄清问题' : 'Answer the clarification above')
                : (zh ? '或用自己的话回答' : 'Or answer in your own words')
            }
            aria-label={zh ? '文字回答' : 'Text answer'}
            disabled={sending}
          />
          <button
            className="rounded-lg border border-amber-400 px-3 py-1.5 text-sm text-amber-900 hover:bg-amber-100 disabled:opacity-50 dark:text-amber-100 dark:hover:bg-amber-900/40"
            onClick={() => void sendText()}
            disabled={!text.trim() || sending}
          >
            {sending ? '…' : (zh ? '发送' : 'Send')}
          </button>
        </div>
      )}
    </div>
  )
}
