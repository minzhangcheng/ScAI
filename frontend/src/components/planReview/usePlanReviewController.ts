import { useCallback, useEffect, useRef, useState } from 'react'

import { useCountdownTimer } from '../../hooks/useCountdownTimer'
import { useTranslation } from '../../i18n/translations'
import { useAppStore } from '../../stores/appStore'
import { MAX_PLAN_DELIVERABLES } from '../../stores/domain'
import type { GateTimingSource, PlanDeliverable } from '../../stores/domain'
import type { GateActionReadiness } from '../analysisPanel/types'

interface FigureRequirement {
  figure_type: string
  description: string
  minimum_count: number
  platform_baseline?: '' | 'annotation' | 'batch' | 'cluster' | 'markers'
}

interface PlanStep {
  id: number
  title: string
  method: string
  input: string
  expected_output: string
  rationale: string
  figure_requirements?: FigureRequirement[]
  allow_text_only?: boolean
  text_only_reason?: string
  depends_on: number[]
  status: string
}

export interface AnalysisPlan {
  id: string
  phase: string
  stage: string
  body?: string
  change_explanation?: string | null
  approved_by?: string | null
  cohort_declaration_id?: string | null
  overview: string
  steps: PlanStep[]
  key_decision_points: string[]
  expected_runtime: string
  status: string
  deliverables?: PlanDeliverable[]
}

export type DeliverableKind = PlanDeliverable['kind']

/** One editable checklist row; empty rows are ignored unless marker ``remove``. */
export interface DeliverableDraftRow {
  key: string
  id: string
  kind: DeliverableKind
  text: string
  /** Marker only: an explicit empty checklist the user asked to clear. */
  remove?: boolean
}

export const DELIVERABLE_KINDS: DeliverableKind[] = ['figure', 'table', 'method']

export function newDeliverableRow(): DeliverableDraftRow {
  return { key: `draft-${Math.random().toString(36).slice(2)}`, id: '', kind: 'figure', text: '' }
}

function rowsFromDeliverables(items: PlanDeliverable[] | undefined): DeliverableDraftRow[] {
  return (items || []).map((item, index) => ({
    key: `${index}-${item.id}`, id: item.id, kind: item.kind, text: item.text,
  }))
}

function isBlankRow(row: DeliverableDraftRow): boolean {
  return !row.id.trim() && !row.text.trim()
}

/** Remove blank rows; report an error for too many, duplicate or blank fields. */
function validateRows(rows: DeliverableDraftRow[]): string | null {
  const kept = rows.filter(row => !isBlankRow(row))
  if (kept.length > MAX_PLAN_DELIVERABLES) return `too_many (max ${MAX_PLAN_DELIVERABLES})`
  const seen = new Set<string>()
  for (const row of kept) {
    const id = row.id.trim()
    if (!id) return 'missing_id'
    if (seen.has(id)) return `duplicate_id:${id}`
    seen.add(id)
    if (!row.text.trim()) return `missing_text:${id}`
  }
  return null
}

function deliverablesChanged(
  rows: DeliverableDraftRow[],
  baseline: PlanDeliverable[] | undefined,
): boolean {
  const kept = rows.filter(row => !isBlankRow(row) || row.remove)
  if (kept.some(row => row.remove)) return true
  const base = baseline || []
  if (kept.length !== base.length) return true
  return kept.some((row, index) => {
    const other = base[index]
    return !other
      || row.id.trim() !== other.id
      || row.kind !== other.kind
      || row.text.trim() !== other.text
  })
}

export interface PlanReviewDialogProps {
  open: boolean
  plan: AnalysisPlan | null
  cohortDeclaration?: import('../../stores/domain').CohortDeclarationSummary | null
  dialogueHtml: string
  phase: string
  round: number
  stage: string
  countdownSeconds: number
  onApprove: (hardWaitConfirmed: boolean) => Promise<void>
  onSkip: (origin?: 'user' | 'client_countdown') => Promise<void>
  onModify: (userInput: string, hardWaitConfirmed: boolean) => Promise<void>
  escalation?: import('../../stores/domain').EscalationRequest | null
  autoSkipEnabled?: boolean
  hardWait?: boolean
  actionReadiness?: GateActionReadiness
  paused?: boolean
  triggerCode?: string | null
  triggerDetail?: string | null
  sampleConflicts?: Array<Record<string, unknown>> | null
  onRetryAnswer?: () => void
  onWithdrawAnswer?: () => Promise<void>
  onPause?: () => Promise<void>
  onResume?: () => Promise<void>
  onStopSummarize?: () => Promise<void>
  /** Identity of the presentation this dialog is rendering. Changing it
   *  invalidates a hard-wait confirmation the user already gave. */
  presentationIdentityKey?: string | null
  /** The identity is current but its plan material is still being fetched. */
  contentLoading?: boolean
  /** The clock expired offline or cannot be verified: the user must decide. */
  timingSource?: GateTimingSource | null
}

function digestText(value: string): string {
  let hash = 0x811c9dc5
  for (let index = 0; index < value.length; index += 1) {
    hash ^= value.charCodeAt(index)
    hash = Math.imul(hash, 0x01000193)
  }
  return (hash >>> 0).toString(16)
}

export function usePlanReviewController({
  open,
  plan,
  cohortDeclaration = null,
  dialogueHtml,
  phase,
  round,
  stage,
  countdownSeconds,
  onApprove,
  onSkip,
  onModify,
  escalation = null,
  autoSkipEnabled = true,
  hardWait = false,
  actionReadiness = 'ready',
  paused = false, triggerCode, triggerDetail, sampleConflicts, onRetryAnswer, onWithdrawAnswer, onPause, onResume, onStopSummarize,
  presentationIdentityKey = null,
  contentLoading = false,
  timingSource = null,
}: PlanReviewDialogProps) {
  const actionsReady = actionReadiness === 'ready' && !paused
  const [userInput, setUserInput] = useState('')
  const language = useAppStore(s => s.language)
  const { t } = useTranslation(language)
  const [expandedSteps, setExpandedSteps] = useState<Set<number>>(new Set())
  const [submitting, setSubmitting] = useState(false)
  const [showModifyInput, setShowModifyInput] = useState(false)
  const [hardWaitConfirmed, setHardWaitConfirmed] = useState(false)
  const [deliverableRows, setDeliverableRows] = useState<DeliverableDraftRow[]>([])
  const [deliverableError, setDeliverableError] = useState<string | null>(null)
  const expiredRef = useRef(false)
  const planDeliverables = plan?.deliverables
  const deliverablesSnapshot = JSON.stringify(planDeliverables || [])
  const planId = plan?.id
  useEffect(() => {
    if (open) {
      expiredRef.current = false
      setHardWaitConfirmed(false)
    }
  }, [open, countdownSeconds, hardWait, presentationIdentityKey])
  useEffect(() => {
    // Each presentation starts from its own checklist; edits that were never
    // submitted are dropped rather than carried into another plan version.
    const parsed = deliverablesSnapshot ? JSON.parse(deliverablesSnapshot) as PlanDeliverable[] : []
    setDeliverableRows(rowsFromDeliverables(parsed))
    setDeliverableError(null)
  }, [presentationIdentityKey, planId, deliverablesSnapshot])
  const hasDeliverableBaseline = Boolean(planDeliverables && planDeliverables.length > 0)
  const deliverableRowsDirty = deliverablesChanged(deliverableRows, planDeliverables)
  const updateDeliverableRow = useCallback((
    key: string, patch: Partial<Pick<DeliverableDraftRow, 'id' | 'kind' | 'text'>>,
  ) => {
    setDeliverableRows(prev => prev.map(row => (
      row.key === key ? { ...row, ...patch, remove: false } : row
    )))
    setDeliverableError(null)
  }, [])
  const addDeliverableRow = useCallback(() => {
    setDeliverableRows(prev => (
      prev.length >= MAX_PLAN_DELIVERABLES ? prev : [...prev, newDeliverableRow()]
    ))
    setDeliverableError(null)
  }, [])
  const removeDeliverableRow = useCallback((key: string) => {
    setDeliverableRows(prev => prev.filter(row => row.key !== key))
    setDeliverableError(null)
  }, [])
  const clearDeliverables = useCallback(() => {
    // An explicit clear is a request, not a blank form; keep one marker row so
    // the submission guidance says "no deliverables" rather than nothing.
    setDeliverableRows([{ ...newDeliverableRow(), remove: true }])
    setDeliverableError(null)
  }, [])
  const resetDeliverables = useCallback(() => {
    setDeliverableRows(rowsFromDeliverables(planDeliverables))
    setDeliverableError(null)
  }, [planDeliverables])
  const handleAutoSkip = useCallback(() => {
    // An offline-expired or unverifiable clock is a manual decision; the
    // browser must never submit one on the user's behalf.
    if (!autoSkipEnabled || hardWait || paused || !actionsReady || timingSource) return
    if (!submitting && !expiredRef.current) {
      expiredRef.current = true
      // The browser only ever fires its own timer, so the origin is explicit:
      // the server verifies the presentation deadline and Pause state and
      // attributes the decision to a timer, never to the user.
      void onSkip('client_countdown').catch(() => { expiredRef.current = false })
    }
  }, [actionReadiness, actionsReady, autoSkipEnabled, hardWait, onSkip, paused, submitting, timingSource])
  const planFingerprint = (plan
    ? `${plan.id}|${plan.status}|${plan.stage}|${digestText(plan.body || '')}|${(plan.body || '').length}|${plan.steps.map(s => `${s.id}:${s.status}`).join(',')}`
    : 'no-plan') + `|${deliverablesSnapshot}`
  const { timeRemaining: countdown, hasCountdown } = useCountdownTimer({
    countdownSeconds: hardWait ? -1 : countdownSeconds,
    onExpire: handleAutoSkip,
    paused,
    resetKey: `${open}-${hardWait}-${paused}-${countdownSeconds}-${planFingerprint}`,
  })
  const minutes = Math.floor(countdown / 60)
  const seconds = countdown % 60
  const timerDisplay = `${minutes}:${seconds.toString().padStart(2, '0')}`
  const timerUrgent = countdown > 0 && countdown <= 30
  const phaseLabel = phase === 'exploration' ? t('planReviewStageExplore') : t('planReviewStageInnovate')
  const stageLabel = stage === 'stage1' ? t('planReviewStage1')
                     : stage === 'stage2' ? t('planReviewStage2') : t('planReviewStageFull')
  const toggleStep = (stepId: number) => {
    setExpandedSteps(prev => {
      const next = new Set(prev)
      if (next.has(stepId)) {
        next.delete(stepId)
      } else {
        next.add(stepId)
      }
      return next
    })
  }
  const handleDownloadDialogue = () => {
    if (!dialogueHtml) return
    const blob = new Blob([dialogueHtml], { type: 'text/html' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = `plan-dialogue-round${round}-${stage}.html`
    a.click()
    URL.revokeObjectURL(url)
  }
  const handleApprove = async () => {
    if (expiredRef.current || submitting || !actionsReady) return
    if (hardWait && !hardWaitConfirmed) return
    expiredRef.current = true
    setSubmitting(true)
    try {
      await onApprove(hardWait ? hardWaitConfirmed : false)
    } catch {
      expiredRef.current = false
    } finally {
      setSubmitting(false)
    }
  }
  const handleSkip = async () => {
    if (expiredRef.current || submitting || hardWait || !actionsReady) return
    expiredRef.current = true
    setSubmitting(true)
    try {
      await onSkip()
    } catch {
      expiredRef.current = false
    } finally {
      setSubmitting(false)
    }
  }
  const handleSubmitModify = async () => {
    const rowsChanged = deliverablesChanged(deliverableRows, planDeliverables)
    if ((!userInput.trim() && !rowsChanged) || !actionsReady) return
    let guidance = userInput.trim()
    if (rowsChanged) {
      const problem = validateRows(deliverableRows)
      if (problem) {
        setDeliverableError(problem)
        return
      }
      guidance = JSON.stringify({
        type: 'edit_plan_deliverables', plan_id: plan?.id, feedback: guidance,
        deliverables: deliverableRows.filter(row => !row.remove && !isBlankRow(row))
          .map(row => ({ id: row.id.trim(), kind: row.kind, text: row.text.trim() })),
      })
    }
    // Asking for a change is not an approval: it stays available while the
    // hard-wait consent box is unchecked. The server interprets the text and
    // refuses to turn an inferred approval into a decision without consent.
    setSubmitting(true)
    try {
      await onModify(guidance, hardWait ? hardWaitConfirmed : false)
      setShowModifyInput(false)
    } catch {
      // The submission hook reports the failure. Keep the user's feedback ready to retry.
    } finally {
      setSubmitting(false)
    }
  }
  return {
    cohortDeclaration, dialogueHtml, expandedSteps, handleApprove, handleDownloadDialogue, handleSkip,
    handleSubmitModify, hasCountdown, phaseLabel, plan, round, hardWait, hardWaitConfirmed,
    setHardWaitConfirmed, setShowModifyInput, setUserInput, showModifyInput, stageLabel, submitting, t,
    timerDisplay, timerUrgent, toggleStep, userInput, escalation, actionReadiness,
    contentLoading, timingSource, paused, triggerCode, triggerDetail, sampleConflicts, onRetryAnswer, onWithdrawAnswer, onPause, onResume, onStopSummarize,
    deliverableRows, deliverableError, deliverableRowsDirty, hasDeliverableBaseline,
    deliverableKinds: DELIVERABLE_KINDS, maxDeliverables: MAX_PLAN_DELIVERABLES,
    updateDeliverableRow, addDeliverableRow, removeDeliverableRow, clearDeliverables,
    resetDeliverables, canSubmitModify: Boolean(userInput.trim()) || deliverableRowsDirty,
  }
}

export type PlanReviewController = ReturnType<typeof usePlanReviewController>
