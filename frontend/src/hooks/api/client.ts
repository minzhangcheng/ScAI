// HTTP client primitives: error type, auth headers, fetch wrapper, store updates.
// Split out of frontend/src/hooks/useApi.ts verbatim.

import { API_BASE } from '../../constants/api'
import { useAppStore, type AppState } from '../../stores/appStore'
import { type StoreUpdates } from '../../utils/transformLoadResponse'
import { isMaskedSecret } from '../../utils/literatureConfig'
import { getToken, clearToken } from '../../utils/authStorage'
import { isTrustedApiUrl } from '../../utils/urlSafety'

export { API_BASE }

export class ApiError extends Error {
  status: number
  code: string
  runtimeStatus: string | null
  details: Record<string, unknown> | null

  constructor(
    status: number,
    code: string,
    message: string,
    runtimeStatus?: string | null,
    details?: Record<string, unknown> | null,
  ) {
    super(message)
    this.name = 'ApiError'
    this.status = status
    this.code = code
    this.runtimeStatus = runtimeStatus ?? null
    this.details = details ?? null
  }
}

export const WS_CONNECT_TIMEOUT_MS = 10_000

function sessionLifecycleTarget(endpoint: string): string | null {
  const match = endpoint.match(/^\/session\/([^/?]+)\/(?:load|ensure)(?:\?|$)/)
  if (!match) return null
  try {
    return decodeURIComponent(match[1])
  } catch {
    return match[1]
  }
}

export function applyStoreUpdates(updates: StoreUpdates): void {
  const store = useAppStore.getState()
  const setSecretFromLoad = (
    current: string,
    incoming: string,
    setter: (value: string) => void,
  ): void => {
    if (!isMaskedSecret(incoming) || !current || isMaskedSecret(current)) {
      setter(incoming)
    }
  }
  if (updates.prompts) {
    for (const [agent, prompt] of Object.entries(updates.prompts)) {
      store.setPrompt(agent as keyof typeof updates.prompts, prompt)
    }
  }
  if (updates.models) {
    for (const [agent, model] of Object.entries(updates.models)) {
      store.setModel(agent as keyof typeof updates.models, model)
    }
  }
  if (updates.temperatures) {
    for (const [agent, temperature] of Object.entries(updates.temperatures)) {
      store.setTemperature(agent as keyof typeof updates.temperatures, temperature)
    }
  }
  if (updates.agentServerConfigs) {
    for (const [agent, config] of Object.entries(updates.agentServerConfigs)) {
      if (!config) continue
      store.setAgentServerConfig(agent as keyof typeof updates.agentServerConfigs, {
        ...config,
      })
    }
  }
  if (updates.agentVisionSettings) {
    for (const [agent, enabled] of Object.entries(updates.agentVisionSettings)) {
      store.setAgentVisionSetting(agent as keyof typeof updates.agentVisionSettings, enabled)
    }
  }
  if (updates.stateVersion != null) store.setStateVersion(updates.stateVersion)
  if (updates.roundWaitSeconds != null) store.setRoundWaitSeconds(updates.roundWaitSeconds)
  // Presence check, not a null check: an absent gate must clear a stale one.
  if ('annotationGateData' in updates) store.setAnnotationGateData(updates.annotationGateData ?? null)
  if ('llmFailureInfo' in updates) {
    if (updates.llmFailureInfo) {
      store.setLlmFailureInfo(updates.llmFailureInfo)
      store.setShowLlmTimeoutDialog(true)
    } else {
      store.clearLlmFailureState()
    }
  }
  if (updates.literatureMode != null) store.setLiteratureMode(updates.literatureMode as AppState['literatureMode'])
  if (updates.deepResearchModel != null) store.setDeepResearchModel(updates.deepResearchModel)
  if (updates.deepResearchLlmBaseUrl != null) store.setDeepResearchLlmBaseUrl(updates.deepResearchLlmBaseUrl)
  if (updates.deepResearchApiKey != null) {
    setSecretFromLoad(store.deepResearchApiKey, updates.deepResearchApiKey, store.setDeepResearchApiKey)
  }
  if (updates.googleApiKey != null) {
    setSecretFromLoad(store.googleApiKey, updates.googleApiKey, store.setGoogleApiKey)
  }
  if (updates.pubmedEmail != null) store.setPubmedEmail(updates.pubmedEmail)
  if (updates.literatureMaxSearchRounds != null) store.setLiteratureMaxSearchRounds(updates.literatureMaxSearchRounds)
  if (updates.runtimeRestoreStatus != null || updates.runtimeRestoreWarning !== undefined) {
    store.hydrateRuntimeRestoreFromSession({
      runtime_restore_status: updates.runtimeRestoreStatus,
      runtime_restore_warning: updates.runtimeRestoreWarning,
    })
  }
}

let fallbackClientIdentity = 0

// Generate UUID using Web Crypto. The process-local fallback is only for
// non-browser/SSR environments and never uses message content.
export function generateId(): string {
  if (typeof crypto !== 'undefined' && crypto.randomUUID) {
    return crypto.randomUUID()
  }
  // Fallback for environments without crypto.randomUUID
  const bytes = new Uint8Array(16)
  if (typeof crypto !== 'undefined' && crypto.getRandomValues) {
    crypto.getRandomValues(bytes)
  } else {
    fallbackClientIdentity += 1
    const value = `${Date.now().toString(16)}${fallbackClientIdentity.toString(16)}`
    for (let i = 0; i < value.length && i < bytes.length * 2; i += 2) {
      bytes[i / 2] = Number.parseInt(value.slice(i, i + 2).padStart(2, '0'), 16)
    }
  }
  bytes[6] = (bytes[6] & 0x0f) | 0x40
  bytes[8] = (bytes[8] & 0x3f) | 0x80
  const hex = Array.from(bytes, b => b.toString(16).padStart(2, '0')).join('')
  return `${hex.slice(0,8)}-${hex.slice(8,12)}-${hex.slice(12,16)}-${hex.slice(16,20)}-${hex.slice(20)}`
}

// Get JWT token from localStorage
function getAuthToken(): string | null {
  return getToken()
}

// Build headers with auth token (exported for raw same-origin API fetch calls)
export function authHeaders(extra?: Record<string, string>): Record<string, string> {
  const token = getAuthToken()
  const headers: Record<string, string> = { ...extra }
  if (token) headers['Authorization'] = `Bearer ${token}`
  return headers
}

/**
 * Attach the bearer token only when *url* is a permitted same-origin /api
 * path.  This is the boundary used by downloads and image previews so an
 * imported or model-authored URL can never receive the credential.
 */
export function authHeadersForUrl(
  url: string,
  extra?: Record<string, string>,
): Record<string, string> {
  const headers: Record<string, string> = { ...extra }
  if (!isTrustedApiUrl(url)) return headers
  const token = getAuthToken()
  if (token) headers['Authorization'] = `Bearer ${token}`
  return headers
}

// Generic fetch wrapper (exported for direct use) — auto-injects Authorization header
export async function apiFetch<T>(
  endpoint: string,
  options?: RequestInit,
  ownsResponse?: () => boolean,
): Promise<T> {
  const token = getAuthToken()
  const isFormData = options?.body instanceof FormData
  const headers: Record<string, string> = {
    ...(isFormData ? {} : { 'Content-Type': 'application/json' }),
    ...(options?.headers as Record<string, string> || {}),
  }
  if (token) {
    headers['Authorization'] = `Bearer ${token}`
  }
  const response = await fetch(`${API_BASE}${endpoint}`, {
    ...options,
    headers,
  })

  // Auto-logout only on auth-related 401 (from middleware, which uses WWW-Authenticate header)
  // Other 401s (e.g., LLM key validation) should NOT clear the user's session
  if (response.status === 401) {
    const isAuthFailure = response.headers.has('WWW-Authenticate')
    if (isAuthFailure) {
      clearToken()
      throw new ApiError(401, 'AUTH_FAILED', 'Authentication failed. Please log in again.')
    }
    // Non-auth 401 — treat as a regular error
    const error = await response.json().catch(() => ({ detail: 'Unauthorized' }))
    const detail = typeof error.detail === 'object' ? error.detail : { message: error.detail || 'Unauthorized' }
    throw new ApiError(401, detail.code || 'UNAUTHORIZED', detail.message || error.detail || 'Unauthorized', detail.runtime_status || null, detail)
  }

  if (!response.ok) {
    const body = await response.json().catch(() => ({ detail: 'Unknown error' }))
    const detail = typeof body.detail === 'object' ? body.detail : { message: body.detail || 'API request failed' }
    const lifecycleSessionId = sessionLifecycleTarget(endpoint)
    if (
      lifecycleSessionId &&
      (detail.code === 'SESSION_GONE' || detail.code === 'SESSION_NOT_FOUND') &&
      (response.status === 404 || response.status === 410)
    ) {
      // Only a load/ensure failure for the active session retires client state.
      // A 404 from an unrelated artifact or nested resource must not do so.
      const store = useAppStore.getState()
      if (
        store.currentSession?.id === lifecycleSessionId
        && (!ownsResponse || ownsResponse())
      ) {
        store.setCurrentSession(null)
        store.clearMessages()
      }
    }
    throw new ApiError(
      response.status,
      detail.code || `HTTP_${response.status}`,
      detail.message || body.detail || 'API request failed',
      detail.runtime_status || null,
      detail,
    )
  }

  if (response.status === 204) return undefined as T

  return response.json()
}
