import { useEffect, useRef, useState } from 'react'

import { useTranslation, type Language } from '../i18n/translations'
import { useAppStore } from '../stores/appStore'
import { HardWaitConfirm } from './escalation/HardWaitConfirm'

interface SupplementaryAnalysisModalProps {
  language: Language
  placeholder: string
  onSubmit: (requestText: string, hardWaitConfirmed?: boolean) => Promise<void>
  /** The current presentation is a hard wait: reuse its confirmation control. */
  hardWaitRequired?: boolean
  /**
   * Identity of the presentation the modal is answering: escalation row id,
   * gate instance and question revision. Consent is bound to this value, so a
   * live refresh that swaps in a new question cannot carry the old checkbox.
   */
  presentationKey?: string | null
  /** Stable per-session/lineage/target suffix so a stale draft survives a refresh. */
  draftKey?: string
  onClose: () => void
}

function draftStorageKey(
  sessionId: string | undefined,
  lineageId: string | undefined,
  draftKey: string | undefined,
) {
  if (!sessionId || !draftKey) return null
  return `scai:supplementary-draft:${sessionId}:${lineageId || 'main'}:${draftKey}`
}

function readDraft(key: string | null): string {
  if (!key) return ''
  try {
    return window.sessionStorage.getItem(key) || ''
  } catch {
    return ''
  }
}

function writeDraft(key: string | null, text: string) {
  if (!key) return
  try {
    if (text) window.sessionStorage.setItem(key, text)
    else window.sessionStorage.removeItem(key)
  } catch {
    // Private-mode storage failures must not block submitting the request.
  }
}

function isUseEscalationAnswer(error: unknown): boolean {
  const value = error as {
    status?: number
    details?: { code?: string }
  } | null
  return value?.status === 409
    && value?.details?.code === 'use_escalation_answer'
}

export function SupplementaryAnalysisModal({
  language,
  placeholder,
  onSubmit,
  hardWaitRequired = false,
  presentationKey,
  draftKey,
  onClose,
}: SupplementaryAnalysisModalProps) {
  const { t } = useTranslation(language)
  const isZh = language === 'zh'
  const sessionId = useAppStore(state => state.currentSession?.id)
  const lineageId = useAppStore(state => state.currentSession?.restoreBranchId)
  const budgetScope = useAppStore(
    state => state.currentSession?.roundLoopPublic?.budgetScope,
  )
  const storageKey = draftStorageKey(sessionId, lineageId, draftKey)
  const consentKey = presentationKey ?? 'unknown-presentation'
  const [text, setText] = useState(() => readDraft(storageKey))
  // Consent is not a boolean surviving the question: it names the row,
  // instance and revision the user actually acknowledged.  A WS refresh that
  // swaps in hard question B therefore invalidates the check made for A.
  const [confirmedFor, setConfirmedFor] = useState<string | null>(null)
  const confirmed = hardWaitRequired && confirmedFor === consentKey
  const previousStorageKey = useRef(storageKey)
  const submittingRef = useRef(false)
  const [submitting, setSubmitting] = useState(false)
  const [error, setError] = useState('')
  const blocked = hardWaitRequired && !confirmed

  // A session/lineage switch starts from that conversation's own draft; text
  // is only retained for the same session/lineage/target.
  useEffect(() => {
    if (previousStorageKey.current === storageKey) return
    previousStorageKey.current = storageKey
    setText(readDraft(storageKey))
    setConfirmedFor(null)
    setError('')
  }, [storageKey])

  const updateText = (value: string) => {
    setText(value)
    writeDraft(storageKey, value)
  }

  const updateConfirmed = (value: boolean) => {
    setConfirmedFor(value ? consentKey : null)
  }

  const handleSubmit = async () => {
    if (!text.trim() || blocked || submittingRef.current) return
    submittingRef.current = true
    setSubmitting(true)
    setError('')
    try {
      // Ordinary waits keep the original one-argument contract; only a hard
      // wait adds the acknowledgement it required.
      if (hardWaitRequired) await onSubmit(text.trim(), confirmed)
      else await onSubmit(text.trim())
      // Durable now; an intentional request later starts a new one.
      writeDraft(storageKey, '')
      onClose()
    } catch (reason) {
      // Keep the modal and the text: the user must re-check a hard wait and
      // submit again against the refreshed question.
      setConfirmedFor(null)
      setError(isZh
        ? '请求未提交，已保留输入内容。请确认当前问题后重试。'
        : 'Not submitted; your text is kept. Review the current question and try again.')
      if (isUseEscalationAnswer(reason)) {
        // The refreshed gate owns the answer form now. Close this stale one;
        // the stored draft reappears when the user opens it again.
        onClose()
      }
    } finally {
      submittingRef.current = false
      setSubmitting(false)
    }
  }

  return (
    <div className="fixed inset-0 z-[60] flex items-center justify-center bg-black/30">
      <div
        role="dialog"
        aria-modal="true"
        aria-label={isZh ? '请求补充分析' : 'Request Supplementary Analysis'}
        className="bg-white dark:bg-surface-900 rounded-2xl shadow-xl w-full max-w-lg mx-4"
      >
        <div className="p-6">
          <h3 className="text-lg font-semibold text-slate-900 dark:text-slate-100 mb-3">
            {isZh ? '请求补充分析' : 'Request Supplementary Analysis'}
          </h3>
          <p className="text-sm text-slate-500 dark:text-slate-400 mb-4">
            {isZh
              ? '请描述您希望进行的补充分析，PI Agent将组织各Agent执行分析后更新报告。'
              : 'Describe the additional analysis you need. The PI Agent will coordinate agents to run the analysis and update the report.'}
          </p>
          {budgetScope && (
            <p className="mb-4 rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-xs text-slate-600 dark:border-slate-700 dark:bg-slate-800/60 dark:text-slate-300">
              {t('supplementaryScopeNotice', { scope: budgetScope })}
            </p>
          )}
          <textarea
            value={text}
            onChange={e => updateText(e.target.value)}
            placeholder={placeholder}
            className="w-full h-32 px-4 py-3 border border-slate-300 dark:border-slate-600 rounded-xl bg-white dark:bg-surface-900 text-slate-800 dark:text-slate-100 text-sm resize-none focus:outline-none focus:ring-2 focus:ring-accent-500"
            autoFocus
          />
          {hardWaitRequired && (
            <div className="mt-4">
              <HardWaitConfirm
                language={language}
                confirmed={confirmed}
                onChange={updateConfirmed}
              />
            </div>
          )}
          {error && (
            <div role="alert" className="mt-3 text-xs text-red-600 dark:text-red-400">
              {error}
            </div>
          )}
          <div className="flex justify-end gap-3 mt-4">
            <button
              onClick={onClose}
              className="px-4 py-2 text-sm text-slate-600 hover:bg-slate-100 rounded-xl"
            >
              {isZh ? '取消' : 'Cancel'}
            </button>
            <button
              onClick={handleSubmit}
              disabled={!text.trim() || submitting || blocked}
              className="px-5 py-2 text-sm font-medium text-white bg-accent-600 hover:bg-accent-700 rounded-xl disabled:opacity-50"
            >
              {submitting
                ? (isZh ? '提交中...' : 'Submitting...')
                : (isZh ? '提交' : 'Submit')}
            </button>
          </div>
        </div>
      </div>
    </div>
  )
}
