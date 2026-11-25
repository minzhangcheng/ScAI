import { describe, it, expect, vi, beforeEach } from 'vitest'
import { renderHook, act } from '@testing-library/react'
import { useSession } from '../api/useSession'
import type { PauseOutcome } from '../api/session/useSessionAnalysis'
import { useAppStore, type Session } from '../../stores/appStore'

const mockFetch = vi.fn()
vi.stubGlobal('fetch', mockFetch)

vi.mock('../../utils/authStorage', () => ({
  getToken: vi.fn(() => 'test-token'),
  clearToken: vi.fn(),
}))

function makeSession(overrides: Partial<Session> = {}): Session {
  return {
    id: 'test-session',
    name: 'Test Session',
    status: 'running',
    currentRound: 2,
    createdAt: new Date().toISOString(),
    instruction: '',
    treatmentGroups: [],
    dataFiles: [],
    biochemistryIndicators: [],
    roundResults: [],
    ...overrides,
  }
}

function pauseResponse(data: Record<string, unknown>, success = true) {
  return {
    ok: true,
    status: 200,
    json: async () => ({ success, message: '', data }),
  }
}

describe('pause response interpretation', () => {
  beforeEach(() => {
    vi.clearAllMocks()
    useAppStore.setState({
      currentSession: makeSession(),
      runtimeRestoreStatus: 'complete',
      runtimeRestoreWarning: null,
    })
  })

  it('marks the session paused and clears an old warning on an ordinary pause', async () => {
    useAppStore.setState({
      currentSession: makeSession({
        status: 'running',
        pauseWarning: 'runtime_not_persisted',
      }),
    })
    mockFetch.mockResolvedValueOnce(
      pauseResponse({ reason: 'paused', status: 'paused' }),
    )

    const { result } = renderHook(() => useSession())
    await act(async () => {
      await result.current.pauseAnalysis()
    })

    const state = useAppStore.getState()
    expect(state.currentSession?.status).toBe('paused')
    expect(state.currentSession?.pauseWarning).toBeNull()
  })

  it('stays paused but keeps the localized runtime warning visible', async () => {
    mockFetch.mockResolvedValueOnce(
      pauseResponse({
        reason: 'paused_runtime_not_persisted',
        status: 'paused',
        warning: 'runtime could not be persisted',
        runtime_persistence: { coherence: 'stale', last_attempt_status: 'failed' },
      }),
    )

    const { result } = renderHook(() => useSession())
    await act(async () => {
      await result.current.pauseAnalysis()
    })

    const state = useAppStore.getState()
    expect(state.currentSession?.status).toBe('paused')
    expect(state.currentSession?.pauseWarning).toBe('runtime_not_persisted')
    expect(state.currentSession?.runtimePersistence).toEqual({
      coherence: 'stale',
      last_attempt_status: 'failed',
    })
  })

  it('leaves a running session running when the pause could not acquire the locks', async () => {
    mockFetch.mockResolvedValueOnce(
      pauseResponse(
        { reason: 'pause_not_acquired', status: 'running' },
        false,
      ),
    )

    const { result } = renderHook(() => useSession())
    let outcome: PauseOutcome | undefined
    await act(async () => {
      outcome = await result.current.pauseAnalysis()
    })

    const state = useAppStore.getState()
    expect(outcome).toEqual({ applied: false, reason: 'pause_not_acquired' })
    expect(state.currentSession?.status).toBe('running')
    // A fresh session has no pause warning field; the refusal must not add one.
    expect(state.currentSession?.pauseWarning).toBeUndefined()
  })

  it('does not apply a late pause result to a newly selected session', async () => {
    let resolveFetch: (value: any) => void = () => undefined
    mockFetch.mockImplementationOnce(
      () => new Promise(resolve => { resolveFetch = resolve }),
    )

    const { result } = renderHook(() => useSession())
    let pending!: Promise<PauseOutcome>
    await act(async () => {
      pending = result.current.pauseAnalysis()
      useAppStore.setState({
        currentSession: makeSession({ id: 'new-session', status: 'running' }),
      })
      resolveFetch(
        pauseResponse({ reason: 'paused_runtime_not_persisted', status: 'paused' }),
      )
      await pending
    })

    const state = useAppStore.getState()
    expect(state.currentSession?.id).toBe('new-session')
    expect(state.currentSession?.status).toBe('running')
    expect(state.currentSession?.pauseWarning).toBeUndefined()
  })

  it('keeps the running status when the forced session save fails', async () => {
    mockFetch.mockResolvedValueOnce({
      ok: false,
      status: 500,
      json: async () => ({
        detail: {
          code: 'session_state_save_failed',
          reason: 'session_state_save_failed',
          message: 'Pause could not persist the frozen session state',
        },
      }),
    })

    const { result } = renderHook(() => useSession())
    await act(async () => {
      await expect(result.current.pauseAnalysis()).rejects.toMatchObject({
        status: 500,
        code: 'session_state_save_failed',
      })
    })

    const state = useAppStore.getState()
    expect(state.currentSession?.status).toBe('running')
    expect(state.currentSession?.pauseWarning).toBeUndefined()
  })
  it.each([
    { socketVersion: 20, expected: 'paused' },
    { socketVersion: 22, expected: 'running' },
  ])('orders an in-flight Pause against state version $socketVersion', async ({ socketVersion, expected }) => {
    useAppStore.setState({ currentSession: makeSession(), stateVersion: 19 })
    let resolvePause!: (value: ReturnType<typeof pauseResponse>) => void
    mockFetch.mockImplementationOnce(() => new Promise(resolve => { resolvePause = resolve }))
    const { result } = renderHook(() => useSession())
    await act(async () => {
      const pending = result.current.pauseAnalysis()
      useAppStore.setState({ currentSession: makeSession({ status: 'running' }), stateVersion: socketVersion })
      resolvePause(pauseResponse({ reason: 'paused', status: 'paused', state_version: 21 }))
      await pending
    })
    expect(useAppStore.getState().currentSession?.status).toBe(expected)
    expect(useAppStore.getState().stateVersion).toBe(Math.max(socketVersion, 21))
  })

})
