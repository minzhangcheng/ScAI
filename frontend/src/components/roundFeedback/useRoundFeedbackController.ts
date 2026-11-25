import { useCallback, useEffect, useRef, useState } from 'react'

import { useClickOutside } from '../../hooks/useClickOutside'
import { useCountdownTimer } from '../../hooks/useCountdownTimer'
import { useTranslation, type Language } from '../../i18n/translations'
import { escalationRequiresExplicitUser } from '../../utils/escalations'
import type { TreatmentGroup } from '../../stores/appStore'
import type { RoundSummary } from '../../types'
import type { GateActionReadiness } from '../analysisPanel/types'
import type { GatePresentationIdentity } from '../../utils/gatePresentation'
import { fetchAndDownload } from '../../utils/download'
import {
  CUSTOM_TYPE_SENTINEL, getTypeOptions, hasCustomOption,
} from '../../utils/dataTypes'

export interface UploadedFileWithAgent {
  file: File
  targetAgent: string
  groupId?: string
  sampleNumber?: number
  dataType?: string
}

export interface RoundFeedbackDialogProps {
  savedDraft?: { message: string; files: UploadedFileWithAgent[] }
  onDraftChange?: (draft: { message: string; files: UploadedFileWithAgent[] }) => void
  roundNumber: number
  maxRounds: number
  roundSummary: RoundSummary
  reportUrl?: string
  language: Language
  countdownSeconds: number  // -1=manual skip only, 0=no wait (auto-skip), positive=countdown
  treatmentGroups: TreatmentGroup[]
  onSend: (
    message: string,
    files: UploadedFileWithAgent[],
    hardWaitConfirmed: boolean,
    presentationIdentity?: GatePresentationIdentity | null,
  ) => Promise<void>
  onSkip: (hardWaitConfirmed: boolean) => Promise<void>
  onRequestSupplementary: (
    requestText: string, hardWaitConfirmed?: boolean,
  ) => Promise<void>
  onStopImmediate?: () => void
  onStopSummarize?: () => void
  isSupplementaryRunning?: boolean
  escalation?: import('../../stores/domain').EscalationRequest | null
  autoSkipEnabled?: boolean
  /** The active gate itself is restricted by the server (sticky). */
  budgetBlocked?: boolean
  /** Supplementary analysis is unavailable (gate restriction or wall clock). */
  supplementBlocked?: boolean
  actionReadiness?: GateActionReadiness
  paused?: boolean
  /** True when the server-published presentation is a hard-wait gate. */
  hardWait?: boolean
  /** Identity of the presentation this dialog is rendering. Changing it
   *  invalidates a hard-wait confirmation the user already gave. */
  presentationIdentityKey?: string | null
  /** Identity captured when this dialog rendered; the submit must match it. */
  presentationIdentity?: GatePresentationIdentity | null
}

export function useRoundFeedbackController({
  savedDraft, onDraftChange, roundNumber,
  maxRounds,
  roundSummary,
  reportUrl,
  language,
  countdownSeconds,
  treatmentGroups,
  onSend,
  onSkip,
  onRequestSupplementary,
  onStopImmediate,
  onStopSummarize,
  isSupplementaryRunning = false,
  escalation = null,
  budgetBlocked = false,
  supplementBlocked = false,
  actionReadiness = 'ready',
  paused = false,
  hardWait = false,
  presentationIdentityKey = null,
  presentationIdentity = null,
}: RoundFeedbackDialogProps) {
  const { t } = useTranslation(language)
  const actionsReady = actionReadiness === 'ready'
  const hardWaitRequired = hardWait || escalationRequiresExplicitUser(escalation ?? undefined)
  const [hardWaitConfirmed, setHardWaitConfirmed] = useState(false)
  useEffect(() => {
    setHardWaitConfirmed(false)
  }, [escalation?.id, escalation?.questionRevision, presentationIdentityKey])
  const isManualMode = countdownSeconds === -1
  const [userInput, setUserInput] = useState(savedDraft?.message ?? '')
  const [files, setFiles] = useState<UploadedFileWithAgent[]>(savedDraft?.files ?? [])
  useEffect(() => {
    onDraftChange?.({ message: userInput, files })
  }, [userInput, files, onDraftChange])
  const [sending, setSending] = useState(false)
  const [downloadingReport, setDownloadingReport] = useState(false)
  const [reportDownloadError, setReportDownloadError] = useState('')
  const [customTypeError, setCustomTypeError] = useState('')
  const [showSupplementaryInput, setShowSupplementaryInput] = useState(false)
  const fileInputRef = useRef<HTMLInputElement>(null)
  // Supplementary analysis must not keep a nested request form open (or
  // reopen one) once the server gate is restricted or the wall clock is out.
  const supplementUnavailable = budgetBlocked || supplementBlocked
  useEffect(() => {
    if (supplementUnavailable) setShowSupplementaryInput(false)
  }, [supplementUnavailable])
  const { timeRemaining, hasCountdown } = useCountdownTimer({
    countdownSeconds,
    // A budget-interrupted gate is server-owned and cannot auto-decide.
    paused: paused || budgetBlocked,
  })
  const [openDropdownIndex, setOpenDropdownIndex] = useState<number | null>(null)
  const dropdownRef = useRef<HTMLDivElement>(null)
  const isLastRound = roundNumber >= (roundSummary.maxRounds ?? maxRounds)
  // A zero wait is resolved by the server round timer (delegated_by="timer");
  // the browser must not submit a "continue" as a user decision first.
  const handleInputChange = useCallback((e: React.ChangeEvent<HTMLTextAreaElement>) => {
    setUserInput(e.target.value)
  }, [])
  const handleDownloadReport = useCallback(async () => {
    if (!reportUrl || downloadingReport) return
    setDownloadingReport(true)
    setReportDownloadError('')
    try {
      await fetchAndDownload(reportUrl, `round_${roundNumber}_report.html`)
    } catch (error) {
      setReportDownloadError(error instanceof Error ? error.message : String(error))
    } finally {
      setDownloadingReport(false)
    }
  }, [reportUrl, roundNumber, downloadingReport])
  const handleSkip = useCallback(async () => {
    if (!actionsReady || paused) return
    if (hardWaitRequired && !hardWaitConfirmed) return
    await onSkip(hardWaitConfirmed)
  }, [actionsReady, hardWaitConfirmed, hardWaitRequired, onSkip, paused])
  const openSupplementaryInput = useCallback(() => {
    if (supplementUnavailable) return
    setShowSupplementaryInput(true)
  }, [supplementUnavailable])
  const handleSend = useCallback(async () => {
    if (sending || !actionsReady || paused) return
    if (hardWaitRequired && !hardWaitConfirmed) return
    if (!userInput.trim() && files.length === 0) return
    const invalidFile = files.find(f =>
      hasCustomOption(getTypeOptions(f.targetAgent)) &&
      (f.dataType === CUSTOM_TYPE_SENTINEL || !f.dataType)
    )
    if (invalidFile) {
      setCustomTypeError(t('customTypeRequired'))
      return
    }
    setSending(true)
    try {
      // The identity is an optional extension of the historical three-argument
      // callback. Callers that render the dialog outside the panel still get
      // the positional signature they relied on.
      if (presentationIdentity) {
        await onSend(
          userInput.trim(), files, hardWaitConfirmed, presentationIdentity,
        )
      } else {
        await onSend(userInput.trim(), files, hardWaitConfirmed)
      }
    } catch (error) {
      console.error('Failed to send input:', error)
    } finally {
      setSending(false)
    }
  }, [userInput, files, sending, onSend, hardWaitConfirmed, hardWaitRequired, presentationIdentity])
  const handleFileSelect = useCallback((e: React.ChangeEvent<HTMLInputElement>) => {
    const selectedFiles = e.target.files
    if (!selectedFiles) return
    const newFiles: UploadedFileWithAgent[] = Array.from(selectedFiles).map(file => ({
      file,
      targetAgent: 'pi',
    }))
    setFiles(prev => [...prev, ...newFiles])
    if (fileInputRef.current) fileInputRef.current.value = ''
  }, [])
  const removeFile = useCallback((index: number) => {
    setFiles(prev => prev.filter((_, i) => i !== index))
  }, [])
  const updateFileAgent = useCallback((index: number, agent: string) => {
    const types = getTypeOptions(agent)
    setFiles(prev => prev.map((f, i) => i === index
      ? { ...f, targetAgent: agent, groupId: undefined, sampleNumber: undefined, dataType: types[0] || undefined }
      : f))
    setOpenDropdownIndex(null)
  }, [])
  const updateFileGroup = useCallback((index: number, groupId: string | undefined) => {
    setFiles(prev => prev.map((f, i) => i === index
      ? { ...f, groupId, sampleNumber: undefined }
      : f))
  }, [])
  const updateFileSample = useCallback((index: number, sampleNumber: number | undefined) => {
    setFiles(prev => prev.map((f, i) => i === index
      ? { ...f, sampleNumber }
      : f))
  }, [])
  const updateFileType = useCallback((index: number, dataType: string) => {
    setFiles(prev => prev.map((f, i) => i === index
      ? { ...f, dataType }
      : f))
  }, [])
  useClickOutside(
    [dropdownRef],
    () => setOpenDropdownIndex(null),
    { enabled: openDropdownIndex !== null, eventType: 'click' },
  )
  const minutes = Math.floor(timeRemaining / 60)
  const seconds = timeRemaining % 60
  const timerDisplay = `${minutes}:${seconds.toString().padStart(2, '0')}`
  const timerUrgent = timeRemaining <= 30
  const pathologyFindings = roundSummary.pathologyFindings || []
  const bioinformaticsFindings = roundSummary.bioinformaticsFindings || []
  const biochemistryFindings = roundSummary.biochemistryFindings || []
  const literatureFindings = roundSummary.literatureFindings || []
  const hasDataRequests = roundSummary.dataRequests && (
    roundSummary.dataRequests.pathology?.length > 0 ||
    roundSummary.dataRequests.biochemistry?.length > 0 ||
    roundSummary.dataRequests.other?.length > 0
  )
  return {
    budgetBlocked,
    supplementBlocked: supplementUnavailable,
    reportUrl, downloadingReport, reportDownloadError, handleDownloadReport,
    bioinformaticsFindings, biochemistryFindings, customTypeError, dropdownRef, fileInputRef,
    files, handleFileSelect, handleInputChange, handleSend, handleSkip, hasCountdown,
    hasDataRequests, isLastRound, isManualMode, isSupplementaryRunning, language,
    literatureFindings, onRequestSupplementary, onStopImmediate, onStopSummarize,
    openDropdownIndex, openSupplementaryInput, pathologyFindings, removeFile, roundNumber,
    roundSummary, sending, setCustomTypeError, setOpenDropdownIndex, setShowSupplementaryInput,
    showSupplementaryInput, t, timerDisplay, timerUrgent,
    treatmentGroups, updateFileAgent, updateFileGroup, updateFileSample, updateFileType, userInput,
    escalation, actionReadiness, hardWaitConfirmed, hardWaitRequired, setHardWaitConfirmed,
    presentationIdentityKey,
  }
}

export type RoundFeedbackController = ReturnType<typeof useRoundFeedbackController>
