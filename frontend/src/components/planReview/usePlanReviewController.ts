import { useCallback, useEffect, useRef, useState } from 'react'

import { useCountdownTimer } from '../../hooks/useCountdownTimer'
import { useTranslation } from '../../i18n/translations'
import { useAppStore } from '../../stores/appStore'

/** Markdown plan sent by the backend for human review. */
export interface PlanReviewPlan {
  key: string
  markdown: string
  stage: string
  round_number: number
  status: string
  /** True when the markdown already contains a pending revision proposal. */
  is_revision: boolean
}

export interface PlanReviewDialogProps {
  open: boolean
  plan: PlanReviewPlan | null
  dialogueHtml: string
  phase: string
  round: number
  stage: string
  countdownSeconds: number
  deadlineAt?: string | null
  onApprove: () => Promise<void>
  onSkip: () => Promise<void>
  onModify: (userInput: string) => Promise<void>
}

export function usePlanReviewController({
  open,
  plan,
  dialogueHtml,
  phase,
  round,
  stage,
  countdownSeconds,
  deadlineAt,
  onApprove,
  onSkip,
  onModify,
}: PlanReviewDialogProps) {
  const [userInput, setUserInput] = useState('')
  const language = useAppStore(s => s.language)
  const { t } = useTranslation(language)
  const [submitting, setSubmitting] = useState(false)
  const [showModifyInput, setShowModifyInput] = useState(false)
  const expiredRef = useRef(false)
  useEffect(() => {
    if (open) {
      expiredRef.current = false
    }
  }, [open, countdownSeconds])
  const handleAutoSkip = useCallback(() => {
    if (!submitting && !expiredRef.current) {
      expiredRef.current = true
      onSkip()
    }
  }, [onSkip, submitting])
  const planFingerprint = plan
    ? `${plan.key}|${plan.status}|${plan.stage}|${plan.round_number}|${plan.is_revision ? 'revision' : 'base'}`
    : 'no-plan'
  const { timeRemaining: countdown, isPaused, pause, resume, hasCountdown } = useCountdownTimer({
    countdownSeconds,
    deadlineAt,
    onExpire: handleAutoSkip,
    resetKey: `${open}-${countdownSeconds}-${planFingerprint}`,
  })
  const minutes = Math.floor(countdown / 60)
  const seconds = countdown % 60
  const timerDisplay = `${minutes}:${seconds.toString().padStart(2, '0')}`
  const timerUrgent = countdown > 0 && countdown <= 30
  const toggleTimerPause = useCallback(() => {
    if (isPaused) resume()
    else pause()
  }, [isPaused, pause, resume])
  const phaseLabel = phase === 'exploration' ? t('planReviewStageExplore') : t('planReviewStageInnovate')
  const stageLabel = stage === 'stage1' ? t('planReviewStage1')
                     : stage === 'stage2' ? t('planReviewStage2') : t('planReviewStageFull')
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
    expiredRef.current = true
    setSubmitting(true)
    try {
      await onApprove()
    } catch {
      expiredRef.current = false
    } finally {
      setSubmitting(false)
    }
  }
  const handleSkip = async () => {
    if (expiredRef.current || submitting) return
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
    dialogueHtml, handleApprove, handleDownloadDialogue, handleSkip,
    handleSubmitModify, hasCountdown, isPaused, phaseLabel, plan, round,
    setShowModifyInput, setUserInput, showModifyInput, stageLabel, submitting, t,
    timerDisplay, timerUrgent, toggleTimerPause, userInput,
  }
}

export type PlanReviewController = ReturnType<typeof usePlanReviewController>
