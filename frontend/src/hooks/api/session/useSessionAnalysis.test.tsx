/**
 * Real hook regression tests for T5 §8.3.3 (PLAN T5-05/T5-06).
 *
 * The network layer is mocked, but the hook, its owner checks and the store
 * version ordering are the production implementation.  Nothing writes a
 * server projection (status/resumeRequired) into the store by hand.
 */
import { act, renderHook } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'

const mocks = vi.hoisted(() => {
  const state: Record<string, unknown> = {
    stateVersion: 0,
    currentSession: null,
    wsConnect: undefined,
  }
  state.setStateVersion = (version: number) => {
    state.stateVersion = version
  }
  state.updateSession = vi.fn((updates: Record<string, unknown>) => {
    const current = state.currentSession as Record<string, unknown> | null
    if (current) state.currentSession = { ...current, ...updates }
  })
  state.hydrateRuntimeRestoreFromSession = vi.fn()
  return { state, apiFetch: vi.fn() }
})

vi.mock('../../../stores/appStore', () => ({
  TASK_STATUSES: [
    'pending', 'running', 'paused', 'failed', 'completed',
    'waiting_input', 'waiting_annotation', 'waiting_plan_review',
    'waiting_species_input', 'generating_report',
  ],
  useAppStore: {
    getState: () => mocks.state,
  },
}))

vi.mock('../../../utils/literatureConfig', () => ({
  buildLiteratureConfigPayload: () => ({}),
}))
vi.mock('../../../utils/gatePresentation', () => ({
  resumeRequestBody: (expected: unknown) => expected,
}))
vi.mock('../../../utils/download', () => ({
  downloadBlob: vi.fn(),
}))
vi.mock('../../../utils/chatOwnership', () => ({
  chatOwnerKey: (id: string, branch?: string) => `${id}:${branch ?? 'main'}`,
}))
vi.mock('../client', () => ({
  API_BASE: '/api',
  apiFetch: mocks.apiFetch,
  authHeaders: () => ({}),
}))

import { useSessionAnalysis } from './useSessionAnalysis'

function session(status: string) {
  return {
    id: 'session-1',
    restoreBranchId: 'main',
    status,
    gateProtocol: {
      gate: 'round_acceptance',
      instanceId: 'instance-1',
      presentationRevision: 3,
      answerState: null,
      resumeRequired: false,
      clientRequestId: null,
      lineageId: 'main',
    },
  }
}

describe('useSessionAnalysis version ordering', () => {
  beforeEach(() => {
    vi.clearAllMocks()
    mocks.apiFetch.mockReset()
    mocks.state.stateVersion = 0
    mocks.state.currentSession = null
  })

  it('does not let a late Resume response overwrite a newer Pause (T5-05)', async () => {
    const paused = session('paused')
    mocks.state.stateVersion = 12
    mocks.state.currentSession = paused
    mocks.apiFetch.mockResolvedValue({
      success: true,
      data: {
        status: 'running',
        state_version: 11,
        needs_reconnect: false,
      },
    })

    const updateSession = vi.fn()
    const { result } = renderHook(() => useSessionAnalysis({
      currentSession: paused as never,
      updateSession,
    }))

    let outcome
    await act(async () => {
      outcome = await result.current.continueRound()
    })

    expect(outcome).toEqual({ applied: false, reason: 'stale_session' })
    expect(updateSession).not.toHaveBeenCalled()
    expect(mocks.state.updateSession).not.toHaveBeenCalled()
    expect((mocks.state.currentSession as { status: string }).status).toBe('paused')
    expect(mocks.state.stateVersion).toBe(12)
  })

  it('does not let a late Pause response turn a newer Resume back to paused (T5-06)', async () => {
    const running = session('running')
    mocks.state.stateVersion = 13
    mocks.state.currentSession = running
    mocks.apiFetch.mockResolvedValue({
      success: true,
      data: {
        status: 'paused',
        state_version: 12,
        reason: 'paused',
      },
    })

    const updateSession = vi.fn()
    const { result } = renderHook(() => useSessionAnalysis({
      currentSession: running as never,
      updateSession,
    }))

    let outcome
    await act(async () => {
      outcome = await result.current.pauseAnalysis()
    })

    expect(outcome).toEqual({ applied: false, reason: 'stale_session' })
    expect(updateSession).not.toHaveBeenCalled()
    expect(mocks.state.updateSession).not.toHaveBeenCalled()
    expect((mocks.state.currentSession as { status: string }).status).toBe('running')
    expect(mocks.state.stateVersion).toBe(13)
  })

  it('accepts a newer Resume and advances the store version', async () => {
    const paused = session('paused')
    mocks.state.stateVersion = 12
    mocks.state.currentSession = paused
    mocks.apiFetch.mockResolvedValue({
      success: true,
      data: {
        status: 'running',
        state_version: 13,
        needs_reconnect: false,
      },
    })

    const updateSession = vi.fn()
    const { result } = renderHook(() => useSessionAnalysis({
      currentSession: paused as never,
      updateSession,
    }))

    let outcome
    await act(async () => {
      outcome = await result.current.continueRound()
    })

    expect(outcome).toEqual({ applied: true, reason: null })
    expect(mocks.state.updateSession).toHaveBeenCalledWith({
      status: 'running',
      pauseWarning: null,
    })
    expect(mocks.state.stateVersion).toBe(13)
  })

  it('keeps the manual continue affordance for a received answer', async () => {
    const waiting = session('waiting_input')
    mocks.state.stateVersion = 20
    mocks.state.currentSession = waiting
    mocks.apiFetch.mockResolvedValue({
      success: true,
      data: {
        status: 'waiting_input',
        state_version: 21,
        answer_state: 'answer_received',
        resume_required: true,
        answer_gate: 'round_acceptance',
        client_request_id: 'req-1',
        pending_answer: {
          instance_id: 'instance-1',
          presentation_revision: 3,
          client_request_id: 'req-1',
        },
      },
    })

    const updateSession = vi.fn()
    const { result } = renderHook(() => useSessionAnalysis({
      currentSession: waiting as never,
      updateSession,
    }))

    let outcome
    await act(async () => {
      outcome = await result.current.continueRound()
    })

    expect(outcome).toMatchObject({
      applied: true,
      reason: 'answer_received',
      retryRequired: true,
    })
    expect(mocks.state.stateVersion).toBe(21)
  })
})
