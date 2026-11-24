import { useCallback, useEffect, useRef, useState } from 'react'

import { useCountdownTimer } from '../../hooks/useCountdownTimer'
import { useTranslation } from '../../i18n/translations'
import { useAppStore } from '../../stores/appStore'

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
  onSkip: () => Promise<void>
  onModify: (userInput: string) => Promise<void>
  escalation?: import('../../stores/domain').EscalationRequest | null
  autoSkipEnabled?: boolean
  hardWait?: boolean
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
}: PlanReviewDialogProps) {
  const [userInput, setUserInput] = useState('')
  const language = useAppStore(s => s.language)
  const { t } = useTranslation(language)
  const [expandedSteps, setExpandedSteps] = useState<Set<number>>(new Set())
  const [submitting, setSubmitting] = useState(false)
  const [showModifyInput, setShowModifyInput] = useState(false)
  const [hardWaitConfirmed, setHardWaitConfirmed] = useState(false)
  const expiredRef = useRef(false)
  useEffect(() => {
    if (open) {
      expiredRef.current = false
      setHardWaitConfirmed(false)
    }
  }, [open, countdownSeconds, hardWait])
  const handleAutoSkip = useCallback(() => {
    if (!autoSkipEnabled || hardWait) return
    if (!submitting && !expiredRef.current) {
      expiredRef.current = true
      onSkip()
    }
  }, [autoSkipEnabled, hardWait, onSkip, submitting])
  const planFingerprint = plan
    ? `${plan.id}|${plan.status}|${plan.stage}|${digestText(plan.body || '')}|${(plan.body || '').length}|${plan.steps.map(s => `${s.id}:${s.status}`).join(',')}`
    : 'no-plan'
  const { timeRemaining: countdown, hasCountdown } = useCountdownTimer({
    countdownSeconds: hardWait ? -1 : countdownSeconds,
    onExpire: handleAutoSkip,
    resetKey: `${open}-${hardWait}-${countdownSeconds}-${planFingerprint}`,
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
    if (expiredRef.current || submitting) return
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
    if (expiredRef.current || submitting || hardWait) return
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
    if (!userInput.trim()) return
    setSubmitting(true)
    try {
      await onModify(userInput.trim())
    } finally {
      setSubmitting(false)
      setShowModifyInput(false)
    }
  }
  return {
    cohortDeclaration, dialogueHtml, expandedSteps, handleApprove, handleDownloadDialogue, handleSkip,
    handleSubmitModify, hasCountdown, phaseLabel, plan, round, hardWait, hardWaitConfirmed,
    setHardWaitConfirmed, setShowModifyInput, setUserInput, showModifyInput, stageLabel, submitting, t,
    timerDisplay, timerUrgent, toggleStep, userInput, escalation,
  }
}

export type PlanReviewController = ReturnType<typeof usePlanReviewController>
