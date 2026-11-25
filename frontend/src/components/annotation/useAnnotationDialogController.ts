import { useCallback, useEffect, useRef, useState } from 'react'

import type { Language } from '../../i18n/translations'
import type { GateActionReadiness } from '../analysisPanel/types'
import { escalationRequiresExplicitUser } from '../../utils/escalations'

export interface AnnotationCitation {
  pmid: string
  title: string
  year?: string | null
  url?: string | null
  source?: string
  used_by_model: boolean
  stale?: boolean
}

export interface ClusterAnnotation {
  cluster_id: string
  cell_type: string
  subtypes: string[]
  key_markers: string[]
  confidence: string  // "high" / "medium" / "low"
  evidence: string
  alternative_cell_types: string[]
  low_confidence_reason: string
  /** Optional so payloads and fixtures written without them still type-check;
   *  the gate mapper always fills both. */
  citations?: AnnotationCitation[]
  /** grounded | pool_only | no_evidence | unavailable */
  citation_status?: string
  user_confirmed: boolean
  user_override: string | null
  group_proportions?: Record<string, number>
  requires_reclustering?: boolean;
  reclustering_reason?: string;
  suggested_reclustering_scope?: string | null;
}

export interface AnnotationConfirmationDialogProps {
  annotations: ClusterAnnotation[]
  tissue: string
  organism: string
  tissueSummary: string
  reportHtmlUrl?: string
  detailedReportUrl?: string
  validationStatus?: string;
  validationSummary?: string;
  validationTextSummary?: string;
  validationResult?: { artifacts?: Array<{ type: string; name: string; path: string }> } & Record<string, any>;
  reclusteringRecommendations?: Array<{
    cluster_id: string; requires_reclustering: boolean;
    reclustering_reason: string; suggested_reclustering_scope?: string | null;
  }>;
  proportionGroupLabels?: string[]
  proportionDimension?: string
  language: Language
  countdownSeconds: number  // countdown for high-confidence auto-confirm
  onConfirm: (annotations: Array<{ cluster_id: string; user_override?: string; user_confirmed: boolean }>, hardWaitConfirmed: boolean) => Promise<void>
  onRequestSupplementary: (
    requestText: string, hardWaitConfirmed?: boolean,
  ) => Promise<void>
  /** Stops the run and summarizes the evidence already collected. */
  onStopSummarize?: () => void
  onClose: () => void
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
  /** Identity of the presentation this dialog is rendering. */
  presentationIdentityKey?: string | null
}

export function useAnnotationDialogController({
  annotations: initialAnnotations,
  tissue,
  organism,
  tissueSummary,
  reportHtmlUrl,
  detailedReportUrl,
  validationSummary,
  validationTextSummary,
  validationResult,
  reclusteringRecommendations,
  proportionGroupLabels = [],
  proportionDimension = 'group',
  language,
  countdownSeconds,
  onConfirm,
  onRequestSupplementary,
  onStopSummarize,
  onClose,
  isSupplementaryRunning = false,
  escalation = null,
  budgetBlocked = false,
  supplementBlocked = false,
  actionReadiness = 'ready',
  paused = false,
  hardWait = false,
  presentationIdentityKey = null,
}: AnnotationConfirmationDialogProps) {
  const actionsReady = actionReadiness === 'ready'
  const hardWaitRequired = hardWait || escalationRequiresExplicitUser(escalation ?? undefined)
  const [hardWaitConfirmed, setHardWaitConfirmed] = useState(false)
  useEffect(() => {
    setHardWaitConfirmed(false)
  }, [escalation?.id, escalation?.questionRevision, presentationIdentityKey])
  const [annotations, setAnnotations] = useState(initialAnnotations)
  const [showSupplementaryInput, setShowSupplementaryInput] = useState(false)
  // Supplementary analysis must not keep a nested request form open (or
  // reopen one) once the server gate is restricted or the wall clock is out.
  const supplementUnavailable = budgetBlocked || supplementBlocked
  useEffect(() => {
    if (supplementUnavailable) setShowSupplementaryInput(false)
  }, [supplementUnavailable])
  const [editingCluster, setEditingCluster] = useState<string | null>(null)
  const [editValue, setEditValue] = useState('')
  const [countdown, setCountdown] = useState(countdownSeconds > 0 ? countdownSeconds : 0)
  const [submitting, setSubmitting] = useState(false)
  const [expandedClusters, setExpandedClusters] = useState<Set<string>>(new Set())
  const intervalRef = useRef<ReturnType<typeof setInterval> | null>(null)
  const annotationKey = JSON.stringify({
    labels: proportionGroupLabels,
    dimension: proportionDimension,
    annotations: initialAnnotations.map(a => [
      a.cluster_id, a.confidence, a.cell_type, a.user_override ?? null,
      a.group_proportions ?? {},
      a.requires_reclustering ?? false, a.reclustering_reason ?? '',
      a.suggested_reclustering_scope ?? null,
    ]),
  })
  useEffect(() => {
    setAnnotations(initialAnnotations)
  }, [annotationKey])
  const lowConfidenceClusters = annotations.filter(a => a.confidence === 'low')
  const allLowConfidenceConfirmed = lowConfidenceClusters.every(a => a.user_confirmed)
  const hasLowConfidence = lowConfidenceClusters.length > 0
  const handleConfirmAll = useCallback(async () => {
    if (!actionsReady || paused) return
    if (hardWaitRequired && !hardWaitConfirmed) return
    setSubmitting(true)
    try {
      const payload = annotations.map(a => ({
        cluster_id: a.cluster_id,
        user_override: a.user_override || undefined,
        user_confirmed: true
      }))
      await onConfirm(payload, hardWaitConfirmed)
    } finally {
      setSubmitting(false)
    }
  }, [actionsReady, annotations, hardWaitConfirmed, hardWaitRequired, onConfirm, paused])
  useEffect(() => {
    // Display only: the server owns gate expiry and records an automatic
    // annotation acceptance as a timer decision. The browser must not submit a
    // user_confirmed confirmation on its own countdown.
    if (countdownSeconds <= 0 || hasLowConfidence || paused || budgetBlocked) return
    intervalRef.current = setInterval(() => {
      setCountdown(prev => (prev <= 1 ? 0 : prev - 1))
    }, 1000)
    return () => {
      if (intervalRef.current) clearInterval(intervalRef.current)
    }
  }, [budgetBlocked, countdownSeconds, hasLowConfidence, paused])
  const stopCountdown = () => {
    setCountdown(0)
    if (intervalRef.current) {
      clearInterval(intervalRef.current)
      intervalRef.current = null
    }
  }
  const handleEdit = (clusterId: string, currentType: string) => {
    stopCountdown()
    setEditingCluster(clusterId)
    setEditValue(currentType)
  }
  const handleSaveEdit = (clusterId: string) => {
    setAnnotations(prev => prev.map(a =>
      a.cluster_id === clusterId
        ? { ...a, user_override: editValue, user_confirmed: true, cell_type: editValue }
        : a
    ))
    setEditingCluster(null)
  }
  const handleConfirmCluster = (clusterId: string) => {
    stopCountdown()
    setAnnotations(prev => prev.map(a =>
      a.cluster_id === clusterId ? { ...a, user_confirmed: true } : a
    ))
  }
  const toggleExpanded = (clusterId: string) => {
    setExpandedClusters(prev => {
      const next = new Set(prev)
      if (next.has(clusterId)) {
        next.delete(clusterId)
      } else {
        next.add(clusterId)
      }
      return next
    })
  }
  return {
    allLowConfidenceConfirmed, annotations, countdown, detailedReportUrl, editingCluster,
    editValue, expandedClusters, handleConfirmAll, handleConfirmCluster, handleEdit,
    budgetBlocked, supplementBlocked: supplementUnavailable,
    handleSaveEdit, hasLowConfidence, initialAnnotations, isSupplementaryRunning, language,
    lowConfidenceClusters, onClose, onRequestSupplementary, onStopSummarize,
    organism, proportionDimension,
    proportionGroupLabels, reclusteringRecommendations, reportHtmlUrl, setEditValue,
    setShowSupplementaryInput, showSupplementaryInput, submitting, tissue, tissueSummary,
    toggleExpanded, validationResult, validationSummary, validationTextSummary,
    escalation, actionReadiness, hardWaitConfirmed, hardWaitRequired, setHardWaitConfirmed,
    presentationIdentityKey,
  }
}

export type AnnotationDialogController = ReturnType<typeof useAnnotationDialogController>
