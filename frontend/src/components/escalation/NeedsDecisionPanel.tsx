import { useEffect, useRef, useState } from 'react'

import { useTranslation, type TranslationKey } from '../../i18n/translations'
import type { Session } from '../../stores/domain'
import { escalationRequiresExplicitUser, openEscalation } from '../../utils/escalations'
import { ExtendDeadlineButton } from '../ExtendDeadlineButton'
import { GateTimingNotice } from '../GateTimingNotice'
import { BlockingReasons } from './BlockingReasons'
import { budgetQuestionText } from './budgetQuestionText'
import { EscalationBanner } from './EscalationBanner'
import { HardWaitConfirm } from './HardWaitConfirm'

type Translate = (key: TranslationKey, params?: Record<string, string | number>) => string

const proposalActionLabels: Record<string, TranslationKey> = {
  close_review: 'confirmProposalCloseReview',
  request_changes: 'confirmProposalRequestChanges',
  stop: 'confirmProposalStop',
  stop_analysis: 'confirmProposalStop',
  stop_run_budget: 'confirmProposalEndAnalysis',
  extend_run_budget: 'confirmProposalExtendBudget',
  accept_run_budget_limitations: 'confirmProposalAcceptBudgetLimits',
  finalize_with_limitations: 'confirmProposalFinalizeWithLimits',
  accept_design: 'confirmProposalAcceptDesign',
  stop_integration: 'confirmProposalStop',
  end_analysis: 'confirmProposalStop',
  finalize: 'confirmProposalFinalize',
  continue: 'confirmProposalContinue',
  approve: 'confirmProposalApprove',
  skip: 'confirmProposalSkip',
  modify: 'confirmProposalModify',
  supplementary: 'confirmProposalSupplementary',
  select: 'confirmProposalSelect',
  let_pi_decide: 'confirmProposalLetPiDecide',
  confirm: 'confirmProposalConfirmLabels',
  accept_pi_labels: 'confirmProposalAcceptPiLabels',
  retry_integration_readiness: 'confirmProposalRetryIntegration',
  integrate_available: 'confirmProposalIntegrate',
}

const proposalContinuationLabels: Record<string, TranslationKey> = {
  stage2_planning: 'confirmProposalContinueStage2',
  continue_workflow: 'confirmProposalContinueWorkflow',
  end_analysis: 'confirmProposalEndAnalysis',
}

interface ProposalRow { label: string; value: string; testId: string }

function textValue(...values: unknown[]): string {
  for (const value of values) {
    if (typeof value === 'string' && value.trim()) return value
  }
  return ''
}

function listValue(value: unknown, pick: (entry: Record<string, unknown>) => string): string {
  if (!Array.isArray(value)) return ''
  return value.map(entry => {
    if (typeof entry === 'string') return entry
    return entry && typeof entry === 'object' ? pick(entry as Record<string, unknown>) : ''
  }).filter(Boolean).join('; ')
}

function proposalObject(action: Record<string, unknown>, t: Translate): string {
  const selections = listValue(action.selections, entry => (
    typeof entry.direction === 'string' ? entry.direction : ''
  ))
  if (selections) return selections
  const overrides = listValue(action.overrides, entry => (
    typeof entry.cluster_id === 'string' ? entry.cluster_id : ''
  ))
  if (overrides) return overrides
  if (action.accept_design === true) return t('confirmProposalObjectDesignChange')
  return typeof action.target === 'string' ? action.target : ''
}

function countValue(value: unknown): number | null {
  return typeof value === 'number' && Number.isFinite(value) ? value : null
}

function proposalAmount(action: Record<string, unknown>, t: Translate): string {
  const parts: string[] = []
  const cycles = countValue(action.extension_cycles)
  if (cycles !== null) {
    parts.push(cycles === 1 ? t('confirmProposalCycleOne') : t('confirmProposalCycles', { count: cycles }))
  }
  const rounds = countValue(action.extension_direction_rounds ?? action.extra_direction_rounds)
  if (rounds !== null) {
    parts.push(rounds === 1
      ? t('confirmProposalDirectionRoundOne')
      : t('confirmProposalDirectionRounds', { count: rounds }))
  }
  const minutes = countValue(action.extension_wall_clock_minutes ?? action.extra_wall_clock_minutes)
  if (minutes !== null) {
    parts.push(minutes === 1 ? t('confirmProposalMinuteOne') : t('confirmProposalMinutes', { count: minutes }))
  }
  return parts.join(' · ')
}

/** Human-readable rows for a recognized action, or null for the raw view. */
function proposalRows(action: Record<string, unknown>, gate: string | null, t: Translate): ProposalRow[] | null {
  const kind = typeof action.control_action === 'string'
    ? action.control_action
    : typeof action.action === 'string' ? action.action : ''
  const endsDirectionSelection = gate === 'direction' && kind === 'select'
    && Array.isArray(action.selections) && action.selections.length === 0
  const label = endsDirectionSelection ? 'confirmProposalEndAnalysis' : proposalActionLabels[kind]
  if (!label) return null
  const rows: ProposalRow[] = [
    { label: t('confirmProposalAction'), value: t(label), testId: 'proposal-action' },
  ]
  const body = textValue(action.requested_change, action.requested_changes, action.user_input, action.request_text, action.guidance, action.reasoning)
  if (body) rows.push({ label: t('confirmProposalDetails'), value: body, testId: 'proposal-details' })
  const object = proposalObject(action, t)
  if (object) rows.push({ label: t('confirmProposalObject'), value: object, testId: 'proposal-object' })
  const amount = proposalAmount(action, t)
  if (amount) rows.push({ label: t('confirmProposalAmount'), value: amount, testId: 'proposal-amount' })
  if (typeof action.continuation === 'string' && action.continuation) {
    const continuation = proposalContinuationLabels[action.continuation]
    rows.push({
      label: t('confirmProposalContinuation'),
      value: continuation ? t(continuation) : action.continuation,
      testId: 'proposal-continuation',
    })
  }
  const limitations = listValue(action.remaining_limitations, entry => (
    typeof entry === 'string' ? entry : ''
  ))
  if (limitations) {
    rows.push({ label: t('confirmProposalLimitations'), value: limitations, testId: 'proposal-limitations' })
  }
  return rows
}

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
      {!paused && proposal && onTextAnswer && (() => {
        const action = proposal.action && typeof proposal.action === 'object'
          ? proposal.action as Record<string, unknown> : {}
        const rows = proposalRows(action, escalation.gate, t)
        const fullData = (
          <pre className="whitespace-pre-wrap break-words text-xs">{JSON.stringify(proposal.action, null, 2)}</pre>
        )
        return (
          <section aria-label={zh ? '确认解析出的动作' : 'Confirm interpreted action'} className="rounded border border-amber-400 p-3">
            <p>{proposal.text}</p>
            {rows ? (
              <div className="grid grid-cols-[auto_1fr] gap-x-3 gap-y-1 text-xs" data-testid="proposal-summary">
                {rows.map(row => (
                  <div key={row.testId} className="contents">
                    <span className="font-medium">{row.label}</span>
                    <span data-testid={row.testId} className="whitespace-pre-wrap break-words">{row.value}</span>
                  </div>
                ))}
              </div>
            ) : (
              <div data-testid="proposal-raw-action" className="space-y-1">
                <p className="text-xs font-medium">{t('confirmProposalUnknownAction')}</p>
                {fullData}
              </div>
            )}
            {rows && (
              <details className="text-xs" data-testid="proposal-full-data">
                <summary className="cursor-pointer font-medium">{t('confirmProposalFullData')}</summary>
                {fullData}
              </details>
            )}
            <button
              data-testid="confirm-interpreted-action"
              disabled={sending || hardWaitBlocked || (!!text.trim() && text.trim() !== proposal.text)}
              onClick={() => void run(() => onTextAnswer(proposal.text, hardWaitConfirmed, proposal.token), true)}>
              {zh ? '确认执行此动作' : 'Confirm this action'}
            </button>
          </section>
        )
      })()}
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
