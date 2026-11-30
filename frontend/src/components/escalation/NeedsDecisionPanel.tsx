import { useEffect, useRef, useState } from 'react'

import { useTranslation } from '../../i18n/translations'
import type { Session } from '../../stores/domain'
import { escalationRequiresExplicitUser, openEscalation } from '../../utils/escalations'
import { ExtendDeadlineButton } from '../ExtendDeadlineButton'
import { GateTimingNotice } from '../GateTimingNotice'
import { BlockingReasons } from './BlockingReasons'
import { budgetQuestionText } from './budgetQuestionText'
import { EscalationBanner } from './EscalationBanner'
import { HardWaitConfirm } from './HardWaitConfirm'

interface Props {
  session: Session | null
  language?: 'en' | 'zh'
  onAnswer: (action: Record<string, unknown>, hardWaitConfirmed?: boolean) => Promise<void>
  onTextAnswer?: (text: string, hardWaitConfirmed?: boolean, confirmationToken?: string) => Promise<void>
  onReview: (gate: string) => void
}

export function NeedsDecisionPanel({
  session, language = 'en', onAnswer, onTextAnswer, onReview,
}: Props) {
  const { t } = useTranslation(language)
  const escalation = openEscalation(session)
  const protocol = session?.gateProtocol
  const owner = `${session?.id}:${session?.restoreBranchId}:${escalation?.id}:${escalation?.questionRevision}`
  const ownerRef = useRef(owner)
  ownerRef.current = owner
  const pendingRef = useRef<object | null>(null)
  const [text, setText] = useState('')
  const [sending, setSending] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [now, setNow] = useState(() => Date.now())
  const [hardWaitConfirmed, setHardWaitConfirmed] = useState(false)
  // The backend enforces explicit confirmation for native hard/authority rows
  // and for any presentation whose gate protocol is a hard wait. The protocol
  // half matters when the row itself is not classified as hard but the
  // published presentation is (server-owned hard wait).
  const protocolHardWait = Boolean(protocol?.hardWait || protocol?.requiresExplicitUser)
  const hardWaitRequired = Boolean(
    escalation
    && (
      escalationRequiresExplicitUser(escalation)
      || (protocolHardWait && Boolean(protocol?.gate) && protocol?.gate === escalation.gate)
    ),
  )
  const hardWaitAnchor = `${escalation?.id ?? ''}:${escalation?.questionRevision ?? ''}:${protocol?.presentationRevision ?? ''}:${hardWaitRequired ? 1 : 0}`
  useEffect(() => {
    setHardWaitConfirmed(false)
  }, [hardWaitAnchor])
  useEffect(() => {
    pendingRef.current = null
    setText('')
    setError(null)
    setSending(false)
    setNow(Date.now())
    setHardWaitConfirmed(false)
  }, [owner])
  useEffect(() => {
    if (!escalation?.deadlineAt) return
    const timer = setInterval(() => setNow(Date.now()), 1000)
    return () => clearInterval(timer)
  }, [escalation?.id, escalation?.deadlineAt])
  if (!escalation) return null
  const stored = escalation.pendingTextProposal
  const presentation = protocol?.gate && protocol.gate === escalation.gate
    && protocol.instanceId === escalation.gateInstanceId ? protocol.presentationRevision ?? null : null
  const proposal = stored && stored.scope.session_id === session?.id
    && stored.scope.lineage_id === (session?.restoreBranchId || 'main')
    && stored.scope.escalation_id === escalation.id && stored.scope.question_revision === escalation.questionRevision
    && stored.scope.gate_instance_id === escalation.gateInstanceId && stored.scope.presentation_revision === presentation
    ? stored : null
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
  const source = escalation.timeoutSource
  const sourceLabel = source === 'round_wait' ? t('batchReviewTimerSourceRoundWait')
    : source === 'unattended' ? t('batchReviewTimerSourceUnattended')
    : source === 'soft' ? t('batchReviewTimerSourceSoft') : t('batchReviewTimerSourceUnknown')
  const capturedSeconds = escalation.timeoutSeconds
    ?? (source === 'round_wait' ? escalation.capturedRoundWaitSeconds : escalation.softTimeoutSeconds)
  let batchTimerNotice: string | null = null
  if (isBatchReview) {
    if (capturedSeconds != null && capturedSeconds >= 0) {
      batchTimerNotice = t('batchReviewTimerSource', { source: sourceLabel, seconds: capturedSeconds })
    } else if (capturedSeconds === -1) {
      batchTimerNotice = t('batchReviewTimerNever', { source: sourceLabel })
    } else if (countdown >= 0 || source) {
      batchTimerNotice = t('batchReviewTimerUnknownWindow', { source: sourceLabel })
    } else {
      batchTimerNotice = t('batchReviewTimerNone')
    }
  }
  const batchTimerPaused = paused && capturedSeconds != null && capturedSeconds >= 0
  const hardWaitBlocked = hardWaitRequired && !hardWaitConfirmed
  // A hard wait must not offer the timer-only "skip" shortcut: the server
  // rejects it (hard_wait_skip_not_allowed), so hide it rather than let the
  // user discover the rejection.
  const visibleOptions = escalation.question.options
    .map((option, index) => ({ option, index }))
    .filter(({ option }) => {
      if (!hardWaitRequired) return true
      const action = option.action as Record<string, unknown> | undefined
      return action?.action !== 'skip'
    })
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
    if (!onTextAnswer || !text.trim() || hardWaitBlocked) return
    await run(() => (
      hardWaitRequired
        ? onTextAnswer(text.trim(), hardWaitConfirmed)
        : onTextAnswer(text.trim())
    ), true)
  }
  // D1: the published cause belongs to the same gate instance the row answers.
  const timingSource = protocol?.gate && protocol.gate === escalation.gate
    ? protocol.timingSource ?? null
    : null
  return (
    <div className="space-y-2">
      <EscalationBanner
        escalation={escalation}
        language={language}
        countdown={timingSource ? -1 : countdown}
      />
      <BlockingReasons reasons={escalation.reasons} language={language} />
      <ExtendDeadlineButton row={escalation} language={language} />
      {batchTimerNotice && (
        <p
          role="status"
          data-testid="batch-review-timer"
          className="text-xs text-amber-800 dark:text-amber-200"
        >
          {batchTimerNotice}
          {batchTimerPaused && (
            <span className="ml-1">{t('batchReviewTimerPaused')}</span>
          )}
        </p>
      )}
      <GateTimingNotice timingSource={timingSource} language={language} />
      {hardWaitRequired && (
        <HardWaitConfirm
          language={language}
          confirmed={hardWaitConfirmed}
          onChange={setHardWaitConfirmed}
        />
      )}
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
        {!paused && visibleOptions.map(({ option, index }) => (
          <button
            key={`${index}-${option.label}`}
            className="rounded-lg border border-amber-400 px-3 py-1.5 text-sm text-amber-900 hover:bg-amber-100 disabled:opacity-50 dark:text-amber-100 dark:hover:bg-amber-900/40"
            onClick={() => void run(() => (
              hardWaitRequired
                ? onAnswer(option.action, hardWaitConfirmed)
                : onAnswer(option.action)
            ))}
            disabled={sending || hardWaitBlocked}
          >
            {budgetQuestionText(escalation, option.label, language)}
            {escalation.question.recommended === index ? ' ★' : ''}
          </button>
        ))}
      </div>
      {!paused && proposal && onTextAnswer && (
        <section aria-label={zh ? '确认解析出的动作' : 'Confirm interpreted action'} className="rounded border border-amber-400 p-3">
          <p>{proposal.text}</p>
          <pre className="whitespace-pre-wrap break-words text-xs">{JSON.stringify(proposal.action, null, 2)}</pre>
          <button disabled={sending || hardWaitBlocked || (!!text.trim() && text.trim() !== proposal.text)}
            onClick={() => void run(() => onTextAnswer(proposal.text, hardWaitConfirmed, proposal.token), true)}>
            {zh ? '确认执行此动作' : 'Confirm this action'}
          </button>
        </section>
      )}
      {!paused && onTextAnswer && (
        <div className="space-y-1">
          {hardWaitRequired && (escalation.gate === 'plan_review' || escalation.gate === 'plan_revision') && (
            <p
              role="note"
              data-testid="hard-wait-use-option"
              className="text-xs text-amber-700 dark:text-amber-200"
            >
              {zh
                ? '硬性计划审批请使用上方的选项按钮完成。'
                : 'For hard plan approval, use the option buttons above.'}
            </p>
          )}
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
              disabled={!text.trim() || sending || hardWaitBlocked}
            >
              {sending ? '…' : (zh ? '发送' : 'Send')}
            </button>
          </div>
        </div>
      )}
    </div>
  )
}
