import { act, render, screen } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { AnalysisPanel } from '../AnalysisPanel'
import { useAppStore, type Session } from '../../stores/appStore'
import { apiFetch } from '../../hooks/useApi'

vi.mock('../../hooks/useApi', () => ({
  apiFetch: vi.fn(),
  generateId: () => 'test-id',
  useConfig: () => ({
    checkStatus: vi.fn(),
    validateApiKey: vi.fn(),
    validateSavedConfig: vi.fn(),
    saveConfig: vi.fn(),
  }),
  useSession: () => ({
    startAnalysis: vi.fn(),
    resumeAnalysis: vi.fn(),
    continueRound: vi.fn(),
    pauseAnalysis: vi.fn(),
    stopAnalysis: vi.fn(),
  }),
  useUserConfig: () => ({
    getUserConfigStatus: vi.fn(),
    validateSavedConfig: vi.fn(),
  }),
}))

const mockApiFetch = apiFetch as unknown as ReturnType<typeof vi.fn>

function pausedSession(overrides: Partial<Session> = {}): Session {
  return {
    id: 'sess-paused-warning',
    name: 'Paused session',
    status: 'paused',
    currentRound: 2,
    createdAt: '2026-07-29T00:00:00Z',
    instruction: 'test',
    treatmentGroups: [],
    dataFiles: [],
    biochemistryIndicators: [],
    roundResults: [],
    ...overrides,
  }
}

describe('paused runtime warning', () => {
  beforeEach(() => {
    mockApiFetch.mockReset()
    mockApiFetch.mockResolvedValue({ success: true, message: '', data: {} })
    useAppStore.setState({
      currentSession: pausedSession(),
      messages: [],
      language: 'en',
      wsConnected: true,
      runtimeRestoreStatus: 'complete',
      runtimeRestoreWarning: null,
    })
  })

  it('keeps the warning visible while the session stays paused', async () => {
    useAppStore.setState({
      currentSession: pausedSession({
        pauseWarning: 'runtime_not_persisted',
      }),
    })

    render(<AnalysisPanel />)
    await act(async () => {
      await Promise.resolve()
    })

    expect(screen.getByText('Paused — runtime not saved')).toBeInTheDocument()
    expect(screen.getByText(/could not be saved/i)).toBeInTheDocument()
    // The session really is paused; Resume stays available.
    expect(screen.getByRole('button', { name: /resume/i })).toBeEnabled()
  })

  it('renders the warning in the selected language', async () => {
    useAppStore.setState({
      language: 'zh',
      currentSession: pausedSession({
        pauseWarning: 'runtime_not_persisted',
      }),
    })

    render(<AnalysisPanel />)
    await act(async () => {
      await Promise.resolve()
    })

    expect(screen.getByText('已暂停，但运行时未保存')).toBeInTheDocument()
  })

  it('shows no pause warning for an ordinary pause', async () => {
    render(<AnalysisPanel />)
    await act(async () => {
      await Promise.resolve()
    })

    expect(screen.queryByText('Paused — runtime not saved')).not.toBeInTheDocument()
  })
})
