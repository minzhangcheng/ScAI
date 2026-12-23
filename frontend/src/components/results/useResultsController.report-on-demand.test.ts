import { act, renderHook } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import { useAppStore, type Session } from '../../stores/appStore'
import { useResultsController } from './useResultsController'

const mocks = vi.hoisted(() => ({
  downloadBlob: vi.fn(),
  getReport: vi.fn(),
}))

vi.mock('../../hooks/useApi', () => ({
  apiFetch: vi.fn(),
  generateId: () => 'test-id',
  useSession: () => ({ getReport: mocks.getReport }),
}))

vi.mock('../../utils/download', () => ({
  downloadBlob: mocks.downloadBlob,
}))

function completedSession(overrides: Partial<Session> = {}): Session {
  return {
    id: 'results-session',
    name: 'Completed session',
    status: 'completed',
    currentRound: 1,
    analysisPhase: 'innovation',
    createdAt: '2026-12-21T00:00:00Z',
    instruction: 'test',
    treatmentGroups: [],
    dataFiles: [],
    biochemistryIndicators: [],
    roundResults: [],
    finalSummary: 'Final summary',
    ...overrides,
  }
}

describe('Results report loading', () => {
  beforeEach(() => {
    mocks.downloadBlob.mockReset()
    mocks.getReport.mockReset()
    useAppStore.setState({
      currentSession: completedSession(),
      language: 'en',
      messages: [],
    } as any)
  })

  it('downloads the summary without fetching the report or exposing report-loading state', async () => {
    const { result } = renderHook(() => useResultsController())

    await act(async () => {
      await Promise.resolve()
    })

    expect(mocks.getReport).not.toHaveBeenCalled()
    expect(result.current).not.toHaveProperty('loadReport')
    expect(result.current).not.toHaveProperty('loading')
    expect(result.current).not.toHaveProperty('error')
    expect(result.current).not.toHaveProperty('report')

    await act(async () => {
      result.current.downloadReport()
    })

    expect(mocks.getReport).not.toHaveBeenCalled()
    expect(mocks.downloadBlob).toHaveBeenCalledTimes(1)
    const [blob, filename] = mocks.downloadBlob.mock.calls[0] as [Blob, string]
    expect(filename).toBe('Completed session.md')
    expect(await blob.text()).toBe('# Completed session\n\nFinal summary')
  })
})
