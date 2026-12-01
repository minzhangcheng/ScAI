import { useCallback, useEffect, useRef, useState } from 'react'
import { X } from 'lucide-react'
import { useCountdownTimer } from '../hooks/useCountdownTimer'
import { GateTimingNotice } from './GateTimingNotice'
import { EscalationBanner } from './escalation/EscalationBanner'
import { countdownSecondsFor, escalationRequiresExplicitUser } from '../utils/escalations'
import type { EscalationRequest } from '../stores/domain'
import type { GateActionReadiness } from './analysisPanel/types'
import { useTranslation } from '../i18n/translations'
import { reportPreviewRouteFromUrl } from '../utils/reportPreview'
import { ErrorBanner } from './shared/ErrorBanner'
import { HardWaitConfirm } from './escalation/HardWaitConfirm'

export interface IntegrationCandidate {
  direction: string
  direction_id?: string
  [k: string]: unknown
}

export interface IntegrationGatePanelProps {
  cycle: number
  candidates: IntegrationCandidate[]
  onSubmit: (selected: IntegrationCandidate[], hardWaitConfirmed: boolean) => Promise<void>
  onFinalize: (hardWaitConfirmed: boolean) => Promise<void>
  onLetPiDecide: (hardWaitConfirmed: boolean) => Promise<void>
  countdownSeconds: number  // -1=manual, 0=no-wait, >0=countdown
  language: string
  reportUrl?: string | null
  onClose: () => void
  open?: boolean
  escalation?: EscalationRequest | null
  autoSkipEnabled?: boolean
  actionReadiness?: GateActionReadiness
  paused?: boolean
  /** True when the server-published presentation is a hard-wait gate. */
  hardWait?: boolean
  /** Identity of the presentation this dialog is rendering. */
  presentationIdentityKey?: string | null
}

export function IntegrationGatePanel({
  cycle,
  candidates,
  onSubmit,
  onFinalize,
  onLetPiDecide,
  countdownSeconds,
  language,
  reportUrl,
  onClose,
  open = true,
  escalation = null,
  actionReadiness = 'ready',
  paused = false,
  hardWait = false,
  presentationIdentityKey = null,
}: IntegrationGatePanelProps) {
  const { t } = useTranslation(language === 'zh' ? 'zh' : 'en')
  const actionsReady = actionReadiness === 'ready'
  const hardWaitRequired = hardWait || escalationRequiresExplicitUser(escalation ?? undefined)
  const [hardWaitConfirmed, setHardWaitConfirmed] = useState(false)
  const hardWaitBlocked = hardWaitRequired && !hardWaitConfirmed
  useEffect(() => {
    setHardWaitConfirmed(false)
  }, [escalation?.id, escalation?.questionRevision, presentationIdentityKey])
  const [sel, setSel] = useState<Record<string, boolean>>({})
  const [submitting, setSubmitting] = useState(false)
  const [actionError, setActionError] = useState<string | null>(null)
  const dialogRef = useRef<HTMLDivElement>(null)
  const previousFocusRef = useRef<HTMLElement | null>(null)
  const candidateKey = candidates
    .map((c, i) => `${c.direction_id ?? String(i)}:${c.direction}`)
    .join('|')
  useEffect(() => {
    setSel({})
    setActionError(null)
  }, [cycle, candidateKey])
  const toggle = (id: string) => setSel((s) => ({ ...s, [id]: !s[id] }))
  const runAction = async (action: (hardWaitConfirmed: boolean) => Promise<void>) => {
    if (submitting || !actionsReady || paused) return
    if (hardWaitRequired && !hardWaitConfirmed) return
    setSubmitting(true)
    setActionError(null)
    try {
      await action(hardWaitConfirmed)
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error)
      setActionError(t('integrationGateActionFailed', { message }))
    } finally {
      setSubmitting(false)
    }
  }

  const submit = async () => {
    const selected = candidates.filter((c, i) => sel[c.direction_id ?? String(i)])
    if (selected.length === 0) {
      setActionError(t('integrationGateSelectRequired'))
      return
    }
    await runAction(confirmed => onSubmit(selected, confirmed))
  }

  const handleFinalize = async () => {
    await runAction(confirmed => onFinalize(confirmed))
  }

  const handleLetPiDecide = async () => {
    await runAction(confirmed => onLetPiDecide(confirmed))
  }

  // Display only: a legacy integration timeout is applied by the server with
  // delegated_by="timer"; the browser must not submit "let PI decide" for it.
  const { timeRemaining, hasCountdown } = useCountdownTimer({
    countdownSeconds,
    paused,
    resetKey: `${cycle}-${candidateKey}`,
  })

  const minutes = Math.floor(timeRemaining / 60)
  const seconds = timeRemaining % 60
  const timerDisplay = hasCountdown ? `${minutes}:${seconds.toString().padStart(2, '0')}` : null

  useEffect(() => {
    if (open) {
      previousFocusRef.current = document.activeElement as HTMLElement
      dialogRef.current?.querySelector<HTMLElement>('[data-autofocus]')?.focus()
      return () => {
        previousFocusRef.current?.focus()
      }
    } else {
      previousFocusRef.current?.focus()
    }
  }, [open])

  const handleKeyDown = useCallback((event: React.KeyboardEvent) => {
    if (event.key === 'Escape') {
      event.stopPropagation()
      onClose()
      return
    }
    if (event.key !== 'Tab') return

    const focusable = Array.from(dialogRef.current?.querySelectorAll<HTMLElement>(
      'button, [href], input, select, textarea, [tabindex]:not([tabindex="-1"])'
    ) ?? []).filter((element) => (
      !element.matches(':disabled')
      && !element.closest('[hidden], [inert], [aria-hidden="true"]')
    ))
    if (focusable.length === 0) return
    const first = focusable[0]
    const last = focusable[focusable.length - 1]
    if (event.shiftKey && document.activeElement === first) {
      event.preventDefault()
      last.focus()
    } else if (!event.shiftKey && document.activeElement === last) {
      event.preventDefault()
      first.focus()
    }
  }, [onClose])

  const titleId = `integration-gate-title-${cycle}`
  const reportPreviewHref = reportPreviewRouteFromUrl(reportUrl)

  if (!open) return null

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/40 p-4 backdrop-blur-sm">
      <div
        role="dialog"
        aria-modal="true"
        aria-labelledby={titleId}
        ref={dialogRef}
        onKeyDown={handleKeyDown}
        className="flex max-h-[90vh] w-full max-w-3xl flex-col overflow-hidden rounded-2xl bg-white dark:bg-surface-900 shadow-2xl"
      >
        <div className="flex items-start justify-between border-b border-slate-200 dark:border-slate-700 px-6 py-4">
          <h2 id={titleId} className="text-xl font-semibold text-slate-900 dark:text-slate-100">
            {t('integrationGateTitle', { cycle })}
          </h2>
          <button
            type="button"
            onClick={onClose}
            aria-label={language === 'zh' ? '关闭' : 'Close'}
            data-autofocus
            className="rounded-lg p-2 text-slate-500 dark:text-slate-400 transition-colors hover:bg-slate-100 dark:hover:bg-slate-800 hover:text-slate-700 dark:hover:text-slate-200"
          >
            <X className="h-5 w-5" aria-hidden="true" />
          </button>
        </div>
        {!actionsReady && (
          <div className="mx-6 mt-4 rounded-lg border border-slate-300 bg-slate-50 px-4 py-2 text-sm text-slate-700 dark:border-slate-600 dark:bg-slate-800/60 dark:text-slate-200">
            {actionReadiness === 'failed'
              ? t('gatePresentationPrepareFailed')
              : actionReadiness === 'received'
                ? t('gateAnswerReceived')
                : t('gatePresentationPreparing')}
          </div>
        )}
        <GateTimingNotice gate="integration" />
        {escalation && (
          <div className="px-6 pt-4">
            <EscalationBanner
              escalation={escalation}
              language={language === 'zh' ? 'zh' : 'en'}
              countdown={countdownSecondsFor(escalation, -1)}
            />
          </div>
        )}
        <div className="space-y-4 overflow-y-auto px-6 py-5">
          {reportPreviewHref && (
            <a
              href={reportPreviewHref}
              target="_blank"
              rel="noopener noreferrer"
              className="inline-flex font-medium text-primary-600 hover:text-primary-700 hover:underline"
            >
              {language === 'zh' ? '查看整合报告' : 'View Integration Report'}
            </a>
          )}
          {timerDisplay && (
            <div className="text-sm text-slate-500 dark:text-slate-400">
              {t('integrationGateCountdown')} {timerDisplay}
            </div>
          )}
          {actionError && (
            <ErrorBanner message={actionError} onDismiss={() => setActionError(null)} />
          )}
          <ul className="space-y-3">
            {candidates.map((candidate, index) => {
              const id = candidate.direction_id ?? String(index)
              return (
                <li key={id}>
                  <label className="flex cursor-pointer items-start gap-3 rounded-xl border border-slate-200 dark:border-slate-700 p-4 transition-colors hover:border-primary-300 hover:bg-primary-50/40 dark:hover:bg-primary-950/30">
                    <input
                      type="checkbox"
                      checked={!!sel[id]}
                      onChange={() => toggle(id)}
                      className="mt-1 h-4 w-4 rounded border-slate-300 text-primary-600 focus:ring-primary-500"
                    />
                    <span className="text-sm leading-6 text-slate-700 dark:text-slate-200">{candidate.direction}</span>
                  </label>
                </li>
              )
            })}
          </ul>
        </div>
        <div className="flex flex-wrap items-end justify-end gap-3 border-t border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-surface-950 px-6 py-4">
          {hardWaitRequired && (
            <div className="mr-auto w-full sm:w-1/2">
              <HardWaitConfirm
                language={language === 'zh' ? 'zh' : 'en'}
                confirmed={hardWaitConfirmed}
                onChange={setHardWaitConfirmed}
              />
            </div>
          )}
          <button
            type="button"
            onClick={handleLetPiDecide}
            disabled={submitting || !actionsReady || hardWaitBlocked}
            className="rounded-lg border border-slate-300 dark:border-slate-600 bg-white dark:bg-surface-900 px-4 py-2 text-sm font-medium text-slate-700 dark:text-slate-200 hover:bg-slate-100 dark:hover:bg-slate-800 disabled:cursor-not-allowed disabled:opacity-50"
          >
            {t('integrationGateLetPiDecide')}
          </button>
          <button
            type="button"
            onClick={handleFinalize}
            disabled={submitting || !actionsReady || hardWaitBlocked}
            className="rounded-lg border border-slate-300 dark:border-slate-600 bg-white dark:bg-surface-900 px-4 py-2 text-sm font-medium text-slate-700 dark:text-slate-200 hover:bg-slate-100 dark:hover:bg-slate-800 disabled:cursor-not-allowed disabled:opacity-50"
          >
            {t('integrationGateFinalize')}
          </button>
          <button
            type="button"
            onClick={submit}
            disabled={submitting || !actionsReady || hardWaitBlocked}
            className="rounded-lg bg-primary-600 px-4 py-2 text-sm font-medium text-white hover:bg-primary-700 disabled:cursor-not-allowed disabled:opacity-50"
          >
            {t('integrationGateContinue')}
          </button>
        </div>
      </div>
    </div>
  )
}
