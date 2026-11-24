import { act, renderHook } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import { ApiError } from '../../../hooks/api/client'
import { useAppStore, type Session } from '../../../stores/appStore'
import { useGateActionSubmission } from '../actions/useGateActionSubmission'

function makeSession(): Session {
  return {
    id: 'session-1',
    name: 'submission',
    status: 'waiting_plan_review',
    currentRound: 2,
    createdAt: '2026-11-12T00:00:00Z',
    instruction: 'test',
    treatmentGroups: [],
    dataFiles: [],
    biochemistryIndicators: [],
    roundResults: [],
    escalations: [],
  } as unknown as Session
}

describe('useGateActionSubmission 409 handling', () => {
  beforeEach(() => {
    useAppStore.setState({ currentSession: makeSession(), messages: [] })
  })

  it('reports a 409 as a stale presentation so the caller can prepare and refresh', async () => {
    const onPresentationStale = vi.fn()
    const onGateActionError = vi.fn()
    const { result } = renderHook(() => useGateActionSubmission({
      currentSession: useAppStore.getState().currentSession,
      stateVersion: 1,
      wsConnect: null,
      onGateActionError,
      onPresentationStale,
    }))
    const error = new ApiError(409, 'stale_gate_instance', 'stale gate instance')
    await act(async () => {
      await expect(result.current.submitGateAction(
        'plan_review',
        () => Promise.reject(error),
        () => {},
      )).rejects.toBe(error)
    })
    expect(onPresentationStale).toHaveBeenCalledWith(error, 'plan_review')
    expect(onGateActionError).toHaveBeenCalledWith(error, 'plan_review')
  })

  it('refreshes the presentation when the annotation gate answers presentation_republished', async () => {
    const onPresentationStale = vi.fn()
    const { result } = renderHook(() => useGateActionSubmission({
      currentSession: useAppStore.getState().currentSession,
      stateVersion: 1,
      wsConnect: null,
      onGateActionError: vi.fn(),
      onPresentationStale,
    }))
    const error = new ApiError(409, 'presentation_republished', 'presentation republished')
    await act(async () => {
      await expect(result.current.submitGateAction(
        'annotation_confirmation',
        () => Promise.reject(error),
        () => {},
      )).rejects.toBe(error)
    })
    expect(onPresentationStale).toHaveBeenCalledWith(error, 'annotation_confirmation')
  })

  it('does not treat other failures as stale presentations', async () => {
    const onPresentationStale = vi.fn()
    const { result } = renderHook(() => useGateActionSubmission({
      currentSession: useAppStore.getState().currentSession,
      stateVersion: 1,
      wsConnect: null,
      onGateActionError: vi.fn(),
      onPresentationStale,
    }))
    const error = new ApiError(500, 'internal_error', 'boom')
    await act(async () => {
      await expect(result.current.submitGateAction(
        'plan_review',
        () => Promise.reject(error),
        () => {},
      )).rejects.toBe(error)
    })
    expect(onPresentationStale).not.toHaveBeenCalled()
  })
})
