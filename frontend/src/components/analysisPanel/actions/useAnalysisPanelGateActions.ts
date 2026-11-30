import { useCallback, useRef, type MutableRefObject } from 'react'

import { apiFetch, generateId } from '../../../hooks/useApi'
import { useAppStore, type Session } from '../../../stores/appStore'
import { chatOwnerKey } from '../../../utils/chatOwnership'
import {
  escalationForGate, gatePresentationIdentity, openEscalation, planGateName,
  planPresentationIdentity, type PlanPresentationOrigin,
} from '../../../utils/escalations'
import {
  answerReceiptFromResponse, presentationIdentityFromProtocol, samePresentationIdentity,
  type GatePresentationIdentity,
} from '../../../utils/gatePresentation'
import { transformGateDecisionRecord, transformGateProtocol } from '../../../utils/transformLoadResponse'
import { useGateActionSubmission } from './useGateActionSubmission'

export type { GateContinuationPending } from './useGateActionSubmission'

/**
 * Body fields for a plan-gate decision. They come from the identity of the
 * presentation the dialog actually rendered, never from a second store read.
 */
function planPresentationBody(
  identity: GatePresentationIdentity | null | undefined,
  origin: PlanPresentationOrigin,
): Record<string, unknown> | null {
  if (!identity) return null
  if (!identity.instanceId && identity.presentationRevision == null) return null
  return {
    origin,
    ...(identity.instanceId ? { gate_instance_id: identity.instanceId } : {}),
    ...(identity.presentationRevision != null
      ? { presentation_revision: identity.presentationRevision } : {}),
    ...(identity.planId ? { plan_id: identity.planId } : {}),
  }
}

function renderedPresentationIsCurrent(
  identity: GatePresentationIdentity | null | undefined,
): boolean {
  if (!identity) return true
  const protocol = useAppStore.getState().currentSession?.gateProtocol
  return samePresentationIdentity(
    identity, presentationIdentityFromProtocol(protocol),
  )
}

function projectPlanReceipt(data: Record<string, unknown> | undefined, session: Session) {
  const store = useAppStore.getState()
  const latest = store.currentSession
  if (!latest || chatOwnerKey(latest.id, latest.restoreBranchId) !== chatOwnerKey(session.id, session.restoreBranchId)) return
  const protocol = latest.gateProtocol
  if (!protocol || latest.status !== 'waiting_plan_review') return
  const receipt = answerReceiptFromResponse(data, presentationIdentityFromProtocol(session.gateProtocol), session)
  if (!receipt || !samePresentationIdentity(receipt, presentationIdentityFromProtocol(protocol))) return
  if (receipt.stateVersion != null && receipt.stateVersion < store.stateVersion) return
  store.updateSession({ gateProtocol: {
    ...protocol, ready: false, answerState: 'answer_received', resumeRequired: receipt.resumeRequired,
    clientRequestId: receipt.clientRequestId, lineageId: receipt.lineageId, stateVersion: receipt.stateVersion,
  } })
}

function buildDirectionsPayload(
  directions: Array<{ direction: string; notes: string; isCustom?: boolean }>,
) {
  return directions.map(direction => ({
    direction: direction.direction,
    notes: direction.notes ?? '',
    is_custom: !!direction.isCustom,
  }))
}

interface GateActionOptions {
  currentSession: Session | null
  stateVersion?: number
  wsConnected: boolean
  wsConnect: (() => void) | null
  setShowAnnotationDialog: (show: boolean) => void
  setShowPlanReviewDialog: (show: boolean) => void
  setShowFeedbackDialog?: (show: boolean) => void
  setShowExplorationDialog: (show: boolean) => void
  setShowIntegrationGateDialog: (show: boolean) => void
  setIntegrationGateData: (data: any) => void
  setIsSupplementaryRunning: (running: boolean) => void
  roundSupplementaryPendingRef: MutableRefObject<boolean>
  onGateActionError?: (error: unknown, action: string) => void
  onPresentationStale?: (error: unknown, action: string) => void
  /** Reload the authoritative session after a stale supplementary tab. */
  reloadSession?: (sessionId: string) => Promise<unknown>
}

export function useAnalysisPanelGateActions(options: GateActionOptions) {
  const { gateContinuationPending, reconnectIfNeeded, submitGateAction } =
    useGateActionSubmission(options)

  /**
   * One id per identical user click on the generic decision panel.
   *
   * Every entry — a structured option, the free-text box, a supplementary
   * request routed through the row, and the native dialogs that fall back to
   * the row — submits through ``submitEscalationAnswer``, so the click id is
   * minted here and nowhere else.  The digest names the click (session, branch,
   * row, question revision, displayed presentation and exact payload), so a
   * retry after a lost response reuses the id while a republished presentation
   * or a different answer gets a new one.
   *
   * A 409 never mints a new id: the click keeps the identity the server may
   * already have recorded for it, and a refused/conflicted click therefore
   * cannot turn into a second, differently-identified answer.  The entry is
   * dropped only after a successful submit, so the *next* deliberate click is a
   * new one.
   */
  const escalationClickIds = useRef<Map<string, string>>(new Map())
  const escalationClickKey = useCallback((
    ownerKey: string | null,
    row: { id: string; questionRevision?: number; gateInstanceId?: string | null },
    presentationRevision: number | null | undefined,
    payload: { action?: Record<string, unknown>; text?: string; confirmation_token?: string },
    hardWaitConfirmed: boolean,
  ) => JSON.stringify([
    ownerKey,
    row.id,
    row.questionRevision ?? null,
    row.gateInstanceId ?? null,
    presentationRevision ?? null,
    payload.action ?? null,
    payload.text ?? null,
    payload.confirmation_token ?? null,
    hardWaitConfirmed,
  ]), [])

  const submitEscalationAnswer = useCallback(async (
    payload: { action?: Record<string, unknown>; text?: string; confirmation_token?: string },
    hardWaitConfirmed = false,
    clientRequestId?: string,
  ) => {
    const session = options.currentSession
    const current = useAppStore.getState().currentSession
    const row = openEscalation(current)
    const viewedRow = openEscalation(session)
    const gateProtocol = current?.gateProtocol
    const protocol = row?.gate && gateProtocol?.gate === row.gate
      && gateProtocol.instanceId === row.gateInstanceId ? gateProtocol : null
    const batch = current?.batchReviewPublic
    const midBatch = current?.midBatchPublic
    const isBatch = row?.context === 'batch_review'
    const isMidBatch = row?.context === 'mid_batch'
    const isHostQuestion = row?.context === 'gate'
      && ['run_budget', 'integration_conclusion_readiness'].includes(
        row?.subcontext || '',
      )
    const ready = isBatch
      ? Boolean(batch?.ready && batch.escalationId === row?.id
        && batch.dispatchId === row?.dispatchId && batch.reviewId === row?.reviewId)
      : isMidBatch
        ? Boolean(midBatch?.ready && midBatch.escalationId === row?.id
          && midBatch.dispatchId === row?.dispatchId
          && midBatch.questionRevision === row?.questionRevision
          && midBatch.status === 'open')
        : isHostQuestion
          ? row?.status === 'open' && row.publicationReady === true
          : Boolean(protocol?.ready && protocol.gate === row?.gate
            && protocol.instanceId === row?.gateInstanceId)
    if (!session || !current || !row || !ready
      || viewedRow?.id !== row.id || viewedRow?.questionRevision !== row.questionRevision
      || (protocol && (session.gateProtocol?.instanceId !== protocol.instanceId
        || session.gateProtocol?.presentationRevision !== protocol.presentationRevision))
      || chatOwnerKey(current.id, current.restoreBranchId)
        !== chatOwnerKey(session.id, session.restoreBranchId)
      || current.status === 'paused' || current.planFormat === 'structured'
      || current.roundLoopPublic?.readOnly) {
      throw new Error('This decision is not ready or is no longer current.')
    }
    let data: any
    // The id is derived from the click the user actually made, never from a
    // fresh read of the store: a retry of the same click must reuse it even if
    // the panel re-rendered in between.
    const clickKey = escalationClickKey(
      chatOwnerKey(current.id, current.restoreBranchId),
      row,
      protocol?.presentationRevision,
      payload,
      hardWaitConfirmed,
    )
    let requestId = clientRequestId
    if (!requestId) {
      const existing = escalationClickIds.current.get(clickKey)
      requestId = existing ?? generateId()
      escalationClickIds.current.set(clickKey, requestId)
    }
    const accepted = await submitGateAction('escalation_answer', async token => {
      const response = await apiFetch<any>(
        `/session/${token.sessionId}/escalations/${row.id}/answer`,
        { method: 'POST', body: JSON.stringify({
          ...payload,
          // Manual answers are always user decisions; the gate instance and
          // revisions prove the user is answering the presentation they saw.
          origin: 'user',
          client_request_id: requestId,
          expected_question_revision: row.questionRevision,
          expected_gate_instance_id: row.gateInstanceId,
          ...(protocol?.presentationRevision != null
            ? { presentation_revision: protocol.presentationRevision }
            : {}),
          ...(hardWaitConfirmed ? { hard_wait_confirmed: true } : {}),
        }) },
      )
      if (response?.success === false) throw new Error(response.message || 'Answer failed')
      data = response?.data
    }, ownerKey => {
      const latest = useAppStore.getState().currentSession
      if (!latest) return
      const updates: Partial<Session> = {
        escalations: (latest.escalations || []).map(item => item.id === row.id ? {
          ...item,
          status: data?.status === 'answered' ? 'answered' : item.status,
          decisionId: data?.decision_id ?? item.decisionId,
          followupQuestion: data?.followup_question ?? item.followupQuestion,
          pendingTextProposal: data?.status === 'needs_confirmation' ? data.proposal : item.pendingTextProposal,
        } : item),
      }
      if (data?.record?.id) {
        const record = transformGateDecisionRecord(data.record)
        updates.gateDecisionRecords = [
          ...(latest.gateDecisionRecords || []).filter(item => item.id !== record.id), record,
        ]
      }
      if (data?.status === 'answered' && isBatch && latest.batchReviewPublic?.escalationId === row.id) {
        updates.batchReviewPublic = { ...latest.batchReviewPublic, ready: false }
      } else if (data?.status === 'answered' && isMidBatch && latest.midBatchPublic?.escalationId === row.id) {
        updates.midBatchPublic = { ...latest.midBatchPublic, ready: false }
      } else if (
        data?.status === 'answered'
        && !isBatch
        && !isMidBatch
        && !isHostQuestion
        && latest.gateProtocol?.instanceId === row.gateInstanceId
      ) {
        updates.gateProtocol = { ...latest.gateProtocol, ready: false }
      }
      useAppStore.getState().updateSession(updates)
      if (row.gate === 'plan_review' || row.gate === 'plan_revision') projectPlanReceipt(data, session)
      reconnectIfNeeded(ownerKey)
    })
    if (!accepted) throw new Error('Another decision is pending or this session changed.')
    // The click is durably answered; a second intentional click is a new one.
    // Failures (including a 409) keep the id so the retry is the same click.
    escalationClickIds.current.delete(clickKey)
  }, [
    options.currentSession, submitGateAction, reconnectIfNeeded,
    escalationClickKey,
  ])

  const answerEscalation = (
    gate: string,
    action: Record<string, unknown>,
    onSent: () => void,
    hardWaitConfirmed = false,
  ) => {
    const row = escalationForGate(options.currentSession, gate)
    if (!row) return null
    const ownerKey = chatOwnerKey(options.currentSession?.id, options.currentSession?.restoreBranchId)
    return { row, run: submitEscalationAnswer({ action }, hardWaitConfirmed).then(() => {
      const current = useAppStore.getState().currentSession
      if (chatOwnerKey(current?.id, current?.restoreBranchId) === ownerKey) onSent()
    }).catch(error => {
      const current = useAppStore.getState().currentSession
      if (chatOwnerKey(current?.id, current?.restoreBranchId) === ownerKey) throw error
    }) }
  }

  const nativeClick = useRef<{ key: string; id: string } | null>(null)
  const nativeDecisionBody = useCallback((
    gate: string, action: string, values: Record<string, unknown>, confirmed: boolean,
  ) => {
    const session = options.currentSession
    const body = { ...values, ...gatePresentationIdentity(session, gate),
      ...(confirmed ? { hard_wait_confirmed: true } : {}) }
    const key = JSON.stringify([session?.id, session?.restoreBranchId, gate, action, body])
    if (nativeClick.current?.key !== key) nativeClick.current = { key, id: generateId() }
    return JSON.stringify({ ...body, client_request_id: nativeClick.current.id })
  }, [options.currentSession])

  const handleConfirmAnnotations = useCallback(async (
    annotations: Array<{ cluster_id: string; user_override?: string; user_confirmed: boolean }>,
    hardWaitConfirmed = false,
  ) => {
    if (!options.currentSession) return
    const escalated = answerEscalation(
      'annotation',
      { action: 'confirm', overrides: annotations },
      () => options.setShowAnnotationDialog(false),
      hardWaitConfirmed,
    )
    if (escalated) {
      await escalated.run.catch(() => options.setShowAnnotationDialog(true))
      return
    }
    await submitGateAction(
      'annotation_confirmation',
      token => {
        options.setShowAnnotationDialog(false)
        return apiFetch(`/session/${token.sessionId}/confirm-annotations`, {
          method: 'POST',
          body: nativeDecisionBody('annotation', 'confirm-annotations', {
            annotations
          }, hardWaitConfirmed),
        })
      },
      (ownerKey) => {
        reconnectIfNeeded(ownerKey)
      },
    ).catch(() => options.setShowAnnotationDialog(true))
  }, [options.currentSession, options.setShowAnnotationDialog, reconnectIfNeeded, submitGateAction, submitEscalationAnswer, nativeDecisionBody])

  const ensureRenderedPresentation = (
    identity: GatePresentationIdentity | null | undefined,
    gate: string,
  ): boolean => {
    if (renderedPresentationIsCurrent(identity)) return true
    options.onPresentationStale?.(
      new Error('The displayed presentation is no longer current.'),
      gate,
    )
    return false
  }

  const lastPlanClick = useRef<{ key: string; id: string } | null>(null)
  const submitPlanAnswer = async (
    action: 'approve' | 'skip' | 'modify', input: string, confirmed: boolean,
    origin: PlanPresentationOrigin, identity?: GatePresentationIdentity | null,
  ) => {
    const session = options.currentSession
    if (!session) return
    const gate = identity?.gate ?? planGateName(session)
    if (!ensureRenderedPresentation(identity, gate)) return
    const presentation = planPresentationBody(identity, origin) ?? planPresentationIdentity(session, origin)
    const payload = action === 'modify' ? { action, user_input: input } : { action }
    const key = JSON.stringify([session.id, session.restoreBranchId, gate, presentation, payload, confirmed])
    if (lastPlanClick.current?.key !== key) lastPlanClick.current = { key, id: generateId() }
    const clientRequestId = lastPlanClick.current.id
    if (escalationForGate(session, gate)) {
      await submitEscalationAnswer({ action: payload }, confirmed, clientRequestId)
      const latest = useAppStore.getState().currentSession
      if (chatOwnerKey(latest?.id, latest?.restoreBranchId) === chatOwnerKey(session.id, session.restoreBranchId)) {
        options.setShowPlanReviewDialog(false)
      }
      return
    }
    let data: Record<string, unknown> | undefined
    await submitGateAction(gate, async token => {
      const response = await apiFetch<{ success?: boolean; message?: string; data?: Record<string, unknown> }>(
        `/session/${token.sessionId}/plan-review`, {
          method: 'POST', body: JSON.stringify({
            ...payload, ...presentation, client_request_id: clientRequestId,
            ...(confirmed ? { hard_wait_confirmed: true } : {}),
          }),
        },
      )
      if (response?.success === false) throw new Error(response.message || 'Plan review failed')
      data = response?.data
    }, ownerKey => {
      projectPlanReceipt(data, session)
      options.setShowPlanReviewDialog(false)
      reconnectIfNeeded(ownerKey)
    })
  }

  const handlePlanApprove = (confirmed = false, identity?: GatePresentationIdentity | null) =>
    submitPlanAnswer('approve', '', confirmed, 'user', identity)
  const handlePlanModify = (input: string, confirmed = false, identity?: GatePresentationIdentity | null) =>
    submitPlanAnswer('modify', input, confirmed, 'user', identity)
  const handlePlanSkip = (origin: PlanPresentationOrigin = 'user', identity?: GatePresentationIdentity | null) =>
    submitPlanAnswer('skip', '', false, origin, identity)

  const withdrawGateAnswer = async () => {
    const session = options.currentSession
    const protocol = session?.gateProtocol
    if (!session || !protocol || protocol.answerState !== 'answer_received' || !protocol.instanceId) return
    type WithdrawData = { gate_protocol?: Parameters<typeof transformGateProtocol>[0]; state_version?: number }
    let data: WithdrawData | undefined
    await submitGateAction('withdraw_gate_answer', async token => {
      const result = await apiFetch<{ data: WithdrawData }>(
        `/session/${token.sessionId}/human-input/withdraw`, {
          method: 'POST', body: JSON.stringify({
            gate: protocol.gate, gate_instance_id: protocol.instanceId,
            presentation_revision: protocol.presentationRevision, client_request_id: protocol.clientRequestId,
          }),
        },
      )
      data = result.data
    }, () => {
      const store = useAppStore.getState()
      const next = transformGateProtocol(data?.gate_protocol)
      const version = Number(data?.state_version)
      if (!next || !Number.isFinite(version) || version < store.stateVersion) return
      store.setStateVersion(version)
      store.updateSession({ gateProtocol: next })
      if (protocol.gate === 'round_acceptance') options.setShowFeedbackDialog?.(true)
      else options.setShowPlanReviewDialog(true)
    }).catch(() => undefined) // The submission owner surfaces the error and refreshes stale revisions.
  }

  const handleChooseDirections = useCallback(async (
    directions: Array<{ direction: string; notes: string; isCustom: boolean }>,
    hardWaitConfirmed = false,
  ) => {
    if (!options.currentSession) return
    const escalated = answerEscalation(
      'direction',
      {
        action: 'select',
        selections: buildDirectionsPayload(directions),
        decision_outcome: 'selected',
      },
      () => options.setShowExplorationDialog(false),
      hardWaitConfirmed,
    )
    if (escalated) {
      await escalated.run.catch(() => options.setShowExplorationDialog(true))
      return
    }
    await submitGateAction(
      'direction_selection',
      token => {
        options.setShowExplorationDialog(false)
        return apiFetch(`/session/${token.sessionId}/choose-direction`, {
          method: 'POST',
          body: nativeDecisionBody('direction', 'choose-direction', {
            directions: buildDirectionsPayload(directions)
          }, hardWaitConfirmed),
        })
      },
      (ownerKey) => {
        reconnectIfNeeded(ownerKey)
      },
    ).catch(() => options.setShowExplorationDialog(true))
  }, [options.currentSession, options.setShowExplorationDialog, reconnectIfNeeded, submitGateAction, submitEscalationAnswer, nativeDecisionBody])

  const handleLetPiDecide = useCallback(async (hardWaitConfirmed = false) => {
    if (!options.currentSession) return
    const escalated = answerEscalation(
      'direction', { action: 'let_pi_decide' },
      () => options.setShowExplorationDialog(false),
      hardWaitConfirmed,
    )
    if (escalated) {
      await escalated.run.catch(() => options.setShowExplorationDialog(true))
      return
    }
    await submitGateAction(
      'direction_selection',
      token => {
        options.setShowExplorationDialog(false)
        return apiFetch(`/session/${token.sessionId}/choose-direction`, {
          method: 'POST',
          body: nativeDecisionBody('direction', 'choose-direction', {
            direction: '',
            let_pi_decide: true
          }, hardWaitConfirmed),
        })
      },
      (ownerKey) => {
        reconnectIfNeeded(ownerKey)
      },
    ).catch(() => options.setShowExplorationDialog(true))
  }, [options.currentSession, options.setShowExplorationDialog, reconnectIfNeeded, submitGateAction, submitEscalationAnswer, nativeDecisionBody])

  const submitIntegrationDirections = async (selected: any[], hardWaitConfirmed = false) => {
    if (!options.currentSession) return
    const escalated = answerEscalation(
      'integration',
      {
        action: 'select',
        selections: buildDirectionsPayload(selected.map(item => ({
          direction: item.direction,
          notes: item.notes ?? '',
          isCustom: !!item.isCustom,
        }))),
        decision_outcome: 'selected',
      },
      () => options.setShowIntegrationGateDialog(false),
      hardWaitConfirmed,
    )
    if (escalated) {
      await escalated.run.catch(() => options.setShowIntegrationGateDialog(true))
      return
    }
    await submitGateAction(
      'integration_selection',
      token => {
        options.setShowIntegrationGateDialog(false)
        return apiFetch(`/session/${token.sessionId}/choose-direction`, {
          method: 'POST',
          body: nativeDecisionBody('integration', 'choose-direction', {
            directions: buildDirectionsPayload(selected.map(item => ({
              direction: item.direction,
              notes: item.notes ?? '',
              isCustom: !!item.isCustom,
            })))
          }, hardWaitConfirmed),
        })
      },
      (ownerKey) => {
        options.setIntegrationGateData(null)
        reconnectIfNeeded(ownerKey)
      },
    ).catch(() => options.setShowIntegrationGateDialog(true))
  }

  const finalizeFromIntegration = async (hardWaitConfirmed = false) => {
    if (!options.currentSession) return
    const escalated = answerEscalation(
      'integration', { action: 'finalize' },
      () => options.setShowIntegrationGateDialog(false),
      hardWaitConfirmed,
    )
    if (escalated) {
      await escalated.run.catch(() => options.setShowIntegrationGateDialog(true))
      return
    }
    await submitGateAction(
      'finalize_integration',
      token => {
        options.setShowIntegrationGateDialog(false)
        return apiFetch(`/session/${token.sessionId}/finalize-from-integration`, {
          method: 'POST',
          body: nativeDecisionBody('integration', 'finalize', {}, hardWaitConfirmed),
        })
      },
      (ownerKey) => {
        options.setIntegrationGateData(null)
        reconnectIfNeeded(ownerKey)
      },
    ).catch(() => options.setShowIntegrationGateDialog(true))
  }

  const handleLetPiDecideIntegration = async (hardWaitConfirmed = false) => {
    if (!options.currentSession) return
    const escalated = answerEscalation(
      'integration', { action: 'let_pi_decide' },
      () => options.setShowIntegrationGateDialog(false),
      hardWaitConfirmed,
    )
    if (escalated) {
      await escalated.run.catch(() => options.setShowIntegrationGateDialog(true))
      return
    }
    await submitGateAction(
      'integration_selection',
      token => {
        options.setShowIntegrationGateDialog(false)
        return apiFetch(`/session/${token.sessionId}/choose-direction`, {
          method: 'POST',
          body: nativeDecisionBody('integration', 'choose-direction', {
            let_pi_decide: true
          }, hardWaitConfirmed),
        })
      },
      (ownerKey) => {
        options.setIntegrationGateData(null)
        reconnectIfNeeded(ownerKey)
      },
    ).catch(() => options.setShowIntegrationGateDialog(true))
  }

  // One id per identical user click: a retry after a lost response reuses it,
  // while a different text or a republished presentation gets a new id.
  const supplementaryClickIds = useRef<Map<string, string>>(new Map())
  const supplementaryClickId = useCallback((
    ownerKey: string, target: string, requestText: string,
    identity: Record<string, unknown>,
  ) => {
    const digest = JSON.stringify({ ownerKey, target, requestText, identity })
    const existing = supplementaryClickIds.current.get(digest)
    if (existing) return existing
    const created = generateId()
    supplementaryClickIds.current.set(digest, created)
    return created
  }, [])

  const handleSupplementaryAnalysis = useCallback(async (
    requestText: string,
    target: 'annotation' | 'direction' | 'round',
    hardWaitConfirmed = false,
  ) => {
    const session = options.currentSession
    const ownerKey = chatOwnerKey(session?.id, session?.restoreBranchId)
    const activeSession = useAppStore.getState().currentSession
    if (
      !session
      || !ownerKey
      || chatOwnerKey(activeSession?.id, activeSession?.restoreBranchId) !== ownerKey
    ) return
    options.setIsSupplementaryRunning(true)
    if (target === 'round') options.roundSupplementaryPendingRef.current = true
    const gate = target === 'annotation' ? 'annotation'
      : target === 'round' ? 'round_acceptance' : 'direction'
    const row = escalationForGate(session, gate)
    const resetRunning = () => {
      const current = useAppStore.getState().currentSession
      if (chatOwnerKey(current?.id, current?.restoreBranchId) === ownerKey) {
        options.setIsSupplementaryRunning(false)
        options.roundSupplementaryPendingRef.current = false
      }
    }
    if (row) {
      try {
        // The row, not this panel, owns the answer identity.  A hard row must
        // carry the acknowledgement the user gave in the modal.
        await submitEscalationAnswer(
          { action: { action: 'supplementary', request_text: requestText } },
          hardWaitConfirmed,
        )
      } catch (error) {
        console.error('Supplementary analysis error:', error)
        resetRunning()
        throw error
      }
      return
    }
    const identity = gatePresentationIdentity(session, gate)
    const clientRequestId = supplementaryClickId(
      ownerKey, target, requestText, identity,
    )
    try {
      const response = await apiFetch<any>(
        `/session/${session.id}/supplementary-analysis`,
        { method: 'POST', body: JSON.stringify({
          request_text: requestText,
          target,
          ...identity,
          client_request_id: clientRequestId,
          ...(hardWaitConfirmed ? { hard_wait_confirmed: true } : {}),
        }) },
      )
      // The request is durable now; a second intentional click is a new one.
      supplementaryClickIds.current.delete(JSON.stringify({
        ownerKey, target, requestText, identity,
      }))
      if (response?.success === false) {
        throw new Error(response.message || 'Supplementary analysis failed')
      }
    } catch (error) {
      console.error('Supplementary analysis error:', error)
      resetRunning()
      const status = (error as { status?: number } | null)?.status
      const detail = (error as { details?: { code?: string } } | null)?.details
      if (status === 409 && detail?.code === 'use_escalation_answer') {
        // This tab was answering a presentation the server already replaced.
        // Load the current question; the draft stays in its own storage and
        // the user must request it again from the row they now see.
        try {
          await options.reloadSession?.(session.id)
        } catch {
          // The refreshed dialog still lets the user retry by hand.
        }
        const language = useAppStore.getState().language
        useAppStore.getState().addMessage({
          id: generateId(),
          type: 'error',
          content: language === 'zh'
            ? '该问题已更新。已保留您的补充草稿，请查看当前问题后再次点击“请求补充分析”。'
            : 'This question has changed. Your supplementary draft was kept; review the current question and click "Request More Analysis" again.',
          timestamp: new Date().toISOString(),
        })
      }
      throw error
    }
  }, [
    options.currentSession, options.setIsSupplementaryRunning,
    options.reloadSession, submitEscalationAnswer, supplementaryClickId,
  ])

  return {
    withdrawGateAnswer,
    submitEscalationAnswer,
    gateContinuationPending,
    handleConfirmAnnotations,
    handlePlanApprove,
    handlePlanSkip,
    handlePlanModify,
    handleChooseDirections,
    handleLetPiDecide,
    submitIntegrationDirections,
    finalizeFromIntegration,
    handleLetPiDecideIntegration,
    handleSupplementaryAnalysis,
  }
}
