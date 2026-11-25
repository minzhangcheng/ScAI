// Shared helpers for the gate answer error contract.
//
// The server rejects a stale or unprepared presentation with 409, but it also
// uses 409 for *user-fixable* rejections of a hard-wait decision (missing
// confirmation, or a skip attempt during a hard wait). Those two families must
// not be confused: a stale presentation is refreshed automatically, while a
// hard-wait rejection is reported to the user so they can confirm/skip-again.

import { ApiError, apiFetch } from '../hooks/api/client'
import { reloadSessionState } from '../hooks/api/websocket/sessionReload'
import { useAppStore } from '../stores/appStore'
import { transformGateProtocol } from './transformLoadResponse'

const HARD_WAIT_REJECTION_CODES = [
  'hard_wait_confirmation_required',
  'hard_wait_skip_not_allowed',
] as const

export type HardWaitRejectionCode = typeof HARD_WAIT_REJECTION_CODES[number]

/** The 409 that means "confirm the hard wait / do not skip it", if this is one. */
export function hardWaitRejectionCode(error: unknown): HardWaitRejectionCode | null {
  if (!(error instanceof ApiError) || error.status !== 409) return null
  const haystack = `${error.code} ${error.message}`
  return HARD_WAIT_REJECTION_CODES.find(code => haystack.includes(code)) ?? null
}

/** A 409 caused by a stale/outdated presentation identity (safe to refresh). */
export function isStalePresentationError(error: unknown): boolean {
  return error instanceof ApiError
    && error.status === 409
    && hardWaitRejectionCode(error) === null
}

/**
 * Reload the session and ask the server to (re)publish the current gate
 * presentation. Best-effort: callers still tell the user to retry.
 */
export async function refreshGatePresentation(sessionId: string): Promise<boolean> {
  try {
    await reloadSessionState(sessionId, () => true)
  } catch {
    // The prepare call below still runs against the server-owned identity.
  }
  const versionAtRequest = useAppStore.getState().stateVersion
  try {
    const response = await apiFetch<any>(
      `/session/${sessionId}/gate-presentation/prepare`,
      { method: 'POST' },
    )
    const data = response?.data
    if (data?.gate) {
      const currentVersion = useAppStore.getState().stateVersion
      const responseVersion = typeof data.state_version === 'number'
        ? data.state_version
        : null
      if (
        currentVersion > versionAtRequest
        && responseVersion !== null
        && responseVersion < currentVersion
      ) {
        // A newer presentation already won the race; keep it.
        return false
      }
      const gateProtocol = transformGateProtocol(data)
      if (gateProtocol) {
        useAppStore.getState().updateSession({ gateProtocol })
        if (responseVersion !== null) {
          useAppStore.getState().setStateVersion(
            Math.max(currentVersion, responseVersion),
          )
        }
        return true
      }
    }
  } catch {
    // Best effort only; the caller's visible message tells the user to retry.
  }
  return false
}
