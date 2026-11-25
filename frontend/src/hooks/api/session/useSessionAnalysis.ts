import { useCallback } from 'react'

import { TASK_STATUSES, useAppStore, type Session } from '../../../stores/appStore'
import { buildLiteratureConfigPayload } from '../../../utils/literatureConfig'
import {
  resumeRequestBody,
  type ResumeExpectation,
} from '../../../utils/gatePresentation'
import { downloadBlob } from '../../../utils/download'
import { chatOwnerKey } from '../../../utils/chatOwnership'
import { API_BASE, apiFetch, authHeaders } from '../client'

interface SessionAnalysisStore {
  currentSession: Session | null
  updateSession: (updates: Partial<Session>) => void
}

/**
 * What the caller may tell the user about a Pause request. The store is still
 * the source of truth for the page; this only distinguishes a retryable
 * refusal (the analysis keeps running) from a stale response that was ignored.
 */
export interface PauseOutcome {
  applied: boolean
  reason: string | null
}

/**
 * Outcome of one Resume/continue request.  ``stale_session`` means the
 * response arrived after a newer authoritative state (for example a Pause
 * response that was already on screen), so nothing was written back.
 * ``retry_required`` is surfaced to the page so it can keep the manual
 * "continue processing" affordance visible when an automatic resume could
 * not start a consumer.
 */
export interface ResumeOutcome {
  applied: boolean
  reason: string | null
  retryRequired?: boolean
}

export function useSessionAnalysis(store: SessionAnalysisStore) {
  const startAnalysis = useCallback(async () => {
    if (!store.currentSession) throw new Error('No active session')
    const session = store.currentSession
    const ownerKey = chatOwnerKey(session.id, session.restoreBranchId)
    const { models, prompts, temperatures } = useAppStore.getState()
    const syncFailures: string[] = []
    const agents = ['pi', 'pathology', 'bioinformatics', 'biochemistry', 'literature', 'painter', 'supervisor', 'technique'] as const
    await Promise.allSettled([
      ...agents.map(agent => apiFetch(`/session/${session.id}/models`, {
        method: 'POST',
        body: JSON.stringify({ session_id: session.id, agent, model: models[agent] }),
      }).catch(e => { syncFailures.push(`model/${agent}`); throw e })),
      ...agents.map(agent => apiFetch(`/session/${session.id}/prompts`, {
        method: 'POST',
        body: JSON.stringify({ session_id: session.id, agent, prompt: prompts[agent] }),
      }).catch(e => { syncFailures.push(`prompt/${agent}`); throw e })),
      ...agents.map(agent => apiFetch(`/session/${session.id}/temperatures`, {
        method: 'POST',
        body: JSON.stringify({ session_id: session.id, agent, temperature: temperatures[agent] }),
      }).catch(e => { syncFailures.push(`temperature/${agent}`); throw e })),
    ])

    const appState = useAppStore.getState()
    const literaturePayload = buildLiteratureConfigPayload(appState)
    await Promise.allSettled([
      apiFetch(`/session/${session.id}/round-wait`, {
        method: 'POST',
        body: JSON.stringify({ round_wait_seconds: appState.roundWaitSeconds }),
      }).catch(e => { syncFailures.push('round_wait'); throw e }),
      apiFetch(`/session/${session.id}/literature-config`, {
        method: 'POST',
        body: JSON.stringify(literaturePayload),
      }).catch(e => { syncFailures.push('literature_config'); throw e }),
    ])

    if (syncFailures.length > 0) {
      const summary = syncFailures.join(', ')
      console.error('[startAnalysis] agent config sync failed:', summary)
      const error: Error & { syncFailures?: string[] } = new Error(
        `Agent config sync failed before starting analysis: ${summary}. Analysis aborted.`,
      )
      error.syncFailures = syncFailures
      throw error
    }
    if (chatOwnerKey(useAppStore.getState().currentSession?.id,
      useAppStore.getState().currentSession?.restoreBranchId) !== ownerKey) return syncFailures
    await apiFetch(`/session/${session.id}/run`, { method: 'POST' })
    if (chatOwnerKey(useAppStore.getState().currentSession?.id,
      useAppStore.getState().currentSession?.restoreBranchId) === ownerKey) {
      store.updateSession({ status: 'running', pauseWarning: null })
    }
    return syncFailures
  }, [store.currentSession, store.updateSession])

  const pauseAnalysis = useCallback(async (): Promise<PauseOutcome> => {
    if (!store.currentSession) throw new Error('No active session')
    const session = store.currentSession
    const ownerKey = chatOwnerKey(session.id, session.restoreBranchId)
    const requestStateVersion = useAppStore.getState().stateVersion
    const response = await apiFetch<any>(`/session/${session.id}/pause`, { method: 'POST' })
    // A delayed response must not project this session's pause outcome onto a
    // session selected while the request was in flight, nor onto a newer
    // state_version of the same session that has already moved on.
    const activeSession = useAppStore.getState().currentSession
    if (
      !activeSession
      || activeSession.id !== session.id
      || chatOwnerKey(activeSession.id, activeSession.restoreBranchId) !== ownerKey
    ) return { applied: false, reason: 'stale_session' }
    const data = response?.data ?? {}
    const currentVersion = useAppStore.getState().stateVersion
    const responseVersion = typeof data.state_version === 'number' ? data.state_version : null
    if ((responseVersion ?? requestStateVersion) < currentVersion) {
      return { applied: false, reason: 'stale_session' }
    }
    const reason = typeof data.reason === 'string' ? data.reason : null
    if (response?.success === false || reason === 'pause_not_acquired') {
      // The backend rolled its freeze and landing marker back: the analysis is
      // still running, so the page must not say paused. The caller surfaces
      // the retryable refusal to the user.
      return { applied: false, reason: reason ?? 'pause_not_acquired' }
    }
    if (
      reason !== null
      && reason !== 'paused'
      && reason !== 'paused_runtime_not_persisted'
    ) return { applied: false, reason }

    const runtimeNotPersisted = reason === 'paused_runtime_not_persisted'
    const updates: Partial<Session> = {}
    if (reason !== null || response?.success === true) updates.status = 'paused'
    // An idempotent "already paused" reply carries no reason; leave the
    // existing runtime warning alone instead of silently clearing it.
    if (reason === 'paused') updates.pauseWarning = null
    if (runtimeNotPersisted) {
      updates.pauseWarning = 'runtime_not_persisted'
      // Mirror the committed projection so the existing persistence banner
      // keeps explaining the failed dump after a reload.
      if (data.runtime_persistence && typeof data.runtime_persistence === 'object') {
        updates.runtimePersistence = data.runtime_persistence
      }
    }
    if (Object.keys(updates).length > 0) store.updateSession(updates)
    if (responseVersion !== null) useAppStore.getState().setStateVersion(responseVersion)
    return { applied: true, reason }
  }, [store.currentSession, store.updateSession])

  const continueRound = useCallback(async (expected?: ResumeExpectation): Promise<ResumeOutcome> => {
    const session = useAppStore.getState().currentSession
    if (!session) throw new Error('No active session')
    const ownerKey = chatOwnerKey(session.id, session.restoreBranchId)
    // T5 §8.3.3: remember the version the request observed.  Every write-back
    // below is ordered against this and against the version the server
    // returned, so a late response can never overwrite newer authority.
    const requestStateVersion = useAppStore.getState().stateVersion
    const response = await apiFetch<any>(`/session/${session.id}/resume`, {
      method: 'POST',
      ...(expected
        ? { body: JSON.stringify(resumeRequestBody(expected)) }
        : {}),
    })
    const activeSession = useAppStore.getState().currentSession
    if (
      !activeSession
      || activeSession.id !== session.id
      || chatOwnerKey(activeSession.id, activeSession.restoreBranchId) !== ownerKey
    ) return { applied: false, reason: 'stale_session' }

    const data = response?.data && typeof response.data === 'object'
      ? response.data as Record<string, unknown>
      : {}
    const currentVersion = useAppStore.getState().stateVersion
    const responseVersion = typeof data.state_version === 'number'
      ? data.state_version
      : null
    if ((responseVersion ?? requestStateVersion) < currentVersion) {
      // A Pause (or another Resume) with a newer authoritative version is
      // already on screen.  Do not apply this older status to the page
      // (T5-05/T5-06).
      return { applied: false, reason: 'stale_session' }
    }
    const acknowledgeVersion = () => {
      if (responseVersion !== null) {
        useAppStore.getState().setStateVersion(responseVersion)
      }
    }

    if (data.runtime_unavailable) {
      // The backend deliberately answers this refusal without reconnecting.
      // Hydrate the durable warning immediately so the existing banner and
      // Re-run action remain visible even when the user does not reload.
      acknowledgeVersion()
      useAppStore.getState().hydrateRuntimeRestoreFromSession({
        runtime_restore_status:
          (data.runtime_restore_status as string | undefined) ?? 'unavailable',
        runtime_restore_warning:
          (data.runtime_restore_warning as string | undefined)
          ?? (response.message
            || 'The saved runtime is unavailable. Re-run the analysis from the input data.'),
      })
      return { applied: true, reason: 'runtime_unavailable' }
    }
    // ``/resume`` reports the real persisted status for every branch that
    // keeps a gate waiting. Apply it locally instead of assuming RUNNING.
    const serverStatus = typeof data.status === 'string'
      && (TASK_STATUSES as readonly string[]).includes(data.status)
      ? data.status as Session['status']
      : null
    const applyServerStatus = () => {
      const current = useAppStore.getState().currentSession
      if (
        serverStatus
        && current
        && chatOwnerKey(current.id, current.restoreBranchId) === ownerKey
      ) {
        useAppStore.getState().updateSession({ status: serverStatus })
      }
    }
    if (response?.success === false) {
      acknowledgeVersion()
      return {
        applied: false,
        reason: typeof data.reason === 'string' ? data.reason : null,
      }
    }
    if (data.needs_decision) {
      acknowledgeVersion()
      if (data.needs_reconnect) {
        const { wsConnect } = useAppStore.getState()
        if (wsConnect) setTimeout(() => wsConnect(), 100)
      }
      return { applied: true, reason: 'needs_decision' }
    }
    if (data.answer_state === 'answer_received' || data.resume_required) {
      // The resume request reached the server but the receipt is still
      // waiting: keep the session in its waiting state and let the page offer
      // the manual retry instead of claiming the analysis is running.
      const current = useAppStore.getState().currentSession
      if (current && chatOwnerKey(current.id, current.restoreBranchId) === ownerKey) {
        const protocol = current.gateProtocol
        if (protocol) {
          const pending = data.pending_answer && typeof data.pending_answer === 'object'
            ? data.pending_answer as Record<string, unknown>
            : null
          useAppStore.getState().updateSession({
            gateProtocol: {
              ...protocol,
              gate: typeof data.answer_gate === 'string'
                ? data.answer_gate
                : protocol.gate,
              instanceId: (typeof data.gate_instance_id === 'string'
                ? data.gate_instance_id
                : typeof pending?.instance_id === 'string'
                  ? pending.instance_id
                  : protocol.instanceId ?? expected?.gate_instance_id ?? null),
              presentationRevision: (typeof data.presentation_revision === 'number'
                ? data.presentation_revision
                : typeof pending?.presentation_revision === 'number'
                  ? pending.presentation_revision
                  : protocol.presentationRevision
                    ?? expected?.presentation_revision ?? null),
              answerState: 'answer_received',
              resumeRequired: data.resume_required !== undefined
                ? Boolean(data.resume_required)
                : true,
              clientRequestId:
                (typeof data.client_request_id === 'string' ? data.client_request_id : null)
                ?? (typeof pending?.client_request_id === 'string' ? pending.client_request_id : null)
                ?? protocol.clientRequestId
                ?? expected?.client_request_id
                ?? null,
              lineageId:
                (typeof data.lineage_id === 'string' ? data.lineage_id : null)
                ?? (typeof pending?.lineage_id === 'string' ? pending.lineage_id : null)
                ?? protocol.lineageId
                ?? expected?.lineage_id
                ?? null,
            },
          })
        }
      }
      applyServerStatus()
      acknowledgeVersion()
      return {
        applied: true,
        reason: data.answer_state === 'supplementary_pending'
          ? 'supplementary_pending'
          : 'answer_received',
        retryRequired: true,
      }
    }
    if (
      Object.prototype.hasOwnProperty.call(data, 'resume_required')
      && data.resume_required === false
    ) {
      // Cold resume of a displayed native gate: the workflow starts but the
      // gate stays waiting for the user's answer. Keep that real status.
      applyServerStatus()
      acknowledgeVersion()
      return { applied: true, reason: null }
    }
    if (serverStatus && serverStatus !== 'running') {
      applyServerStatus()
      acknowledgeVersion()
      return { applied: true, reason: null }
    }
    const activeStatus = useAppStore.getState().currentSession?.status
    if (activeStatus === 'waiting_plan_review') {
      // Generic resume never approves or skips a plan gate (M7).
      acknowledgeVersion()
      return { applied: true, reason: 'waiting_plan_review' }
    }
    useAppStore.getState().updateSession({ status: 'running', pauseWarning: null })
    acknowledgeVersion()
    if (data.needs_reconnect) {
      const { wsConnect } = useAppStore.getState()
      if (wsConnect) setTimeout(() => wsConnect(), 100)
    }
    return { applied: true, reason: null }
  }, [])
  const resumeAnalysis = continueRound

  const stopAnalysis = useCallback(async (action: 'immediate' | 'summarize') => {
    if (!store.currentSession) throw new Error('No active session')
    const session = store.currentSession
    const ownerKey = chatOwnerKey(session.id, session.restoreBranchId)
    await apiFetch(`/session/${session.id}/stop`, {
      method: 'POST',
      body: JSON.stringify({ action }),
    })
    const activeSession = useAppStore.getState().currentSession
    if (chatOwnerKey(activeSession?.id, activeSession?.restoreBranchId) === ownerKey) {
      store.updateSession({
        status: action === 'immediate' ? 'paused' : 'generating_report',
        pauseWarning: null,
      })
    }
  }, [store.currentSession, store.updateSession])

  const exportState = useCallback(async () => {
    if (!store.currentSession) throw new Error('No active session')
    const response = await fetch(`${API_BASE}/session/${store.currentSession.id}/export`, {
      method: 'GET',
      headers: authHeaders(),
    })
    if (!response.ok) throw new Error('Failed to export state')
    downloadBlob(await response.blob(), `${store.currentSession.id}_export.tar.gz`)
  }, [store.currentSession])

  const getReport = useCallback(async () => {
    if (!store.currentSession) throw new Error('No active session')
    return apiFetch<any>(`/session/${store.currentSession.id}/report`)
  }, [store.currentSession])

  return {
    startAnalysis, pauseAnalysis, resumeAnalysis, continueRound, stopAnalysis, exportState, getReport,
  }
}
