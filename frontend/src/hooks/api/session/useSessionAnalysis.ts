import { useCallback } from 'react'

import { useAppStore, type Session } from '../../../stores/appStore'
import { buildLiteratureConfigPayload } from '../../../utils/literatureConfig'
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

  const continueRound = useCallback(async () => {
    const session = useAppStore.getState().currentSession
    if (!session) throw new Error('No active session')
    const ownerKey = chatOwnerKey(session.id, session.restoreBranchId)
    const response = await apiFetch<any>(`/session/${session.id}/resume`, { method: 'POST' })
    // A delayed response must not project the previous session's runtime
    // refusal onto a session selected while the request was in flight.
    const activeSession = useAppStore.getState().currentSession
    if (
      !activeSession
      || activeSession.id !== session.id
      || chatOwnerKey(activeSession.id, activeSession.restoreBranchId) !== ownerKey
    ) return
    if (response?.data?.runtime_unavailable) {
      // The backend deliberately answers this refusal without reconnecting.
      // Hydrate the durable warning immediately so the existing banner and
      // Re-run action remain visible even when the user does not reload.
      const data = response.data
      useAppStore.getState().hydrateRuntimeRestoreFromSession({
        runtime_restore_status: data.runtime_restore_status ?? 'unavailable',
        runtime_restore_warning: data.runtime_restore_warning
          ?? (response.message
            || 'The saved runtime is unavailable. Re-run the analysis from the input data.'),
      })
      return
    }
    if (response?.success === false) return
    if (response?.data?.needs_decision) {
      if (response?.data?.needs_reconnect) {
        const { wsConnect } = useAppStore.getState()
        if (wsConnect) setTimeout(() => wsConnect(), 100)
      }
      return
    }
    useAppStore.getState().updateSession({ status: 'running', pauseWarning: null })
    if (response?.data?.needs_reconnect) {
      const { wsConnect } = useAppStore.getState()
      if (wsConnect) setTimeout(() => wsConnect(), 100)
    }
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
