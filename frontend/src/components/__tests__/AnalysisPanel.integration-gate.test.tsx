import { act, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { AnalysisPanel } from '../AnalysisPanel'
import { useAppStore, type Message, type Session } from '../../stores/appStore'

const sessionMocks = vi.hoisted(() => ({
  startAnalysis: vi.fn(),
  resumeAnalysis: vi.fn(),
  continueRound: vi.fn().mockResolvedValue(undefined),
  pauseAnalysis: vi.fn(),
  stopAnalysis: vi.fn(),
  apiFetch: vi.fn().mockResolvedValue(undefined),
}))

vi.mock('../../hooks/useApi', () => ({
  apiFetch: sessionMocks.apiFetch,
  generateId: () => 'test-id',
  useConfig: () => ({
    checkStatus: vi.fn(),
    validateApiKey: vi.fn(),
    validateSavedConfig: vi.fn(),
    saveConfig: vi.fn(),
  }),
  useSession: () => sessionMocks,
  useUserConfig: () => ({
    getUserConfigStatus: vi.fn(),
    validateSavedConfig: vi.fn(),
  }),
}))

function makeSession(status: Session['status'], analysisPhase: Session['analysisPhase'] = 'integration'): Session {
  return {
    id: 'session-1',
    name: 'Integration gate regression',
    status,
    currentRound: 9,
    analysisPhase,
    createdAt: '2026-07-08T00:00:00Z',
    instruction: 'test',
    treatmentGroups: [],
    dataFiles: [],
    biochemistryIndicators: [],
    roundResults: [],
  }
}

const integrationGateMessage: Message = {
  id: 'gate-1',
  type: 'integration_gate',
  timestamp: '2026-07-08T00:00:00Z',
  content: {
    cycle: 2,
    candidates: [{ direction: 'Stale integration direction' }],
    html_url: '/report',
  },
}

const innovationWaitingSummary: Message = {
  id: 'round-9',
  type: 'round_summary',
  agent: 'pi',
  timestamp: '2026-07-08T01:00:00Z',
  content: {
    round: 9,
    phase: 'innovation',
    status: 'waiting_input',
    summary: 'Innovation round is waiting for ordinary feedback.',
    findings: [],
    data_requests: {},
  },
}

describe('AnalysisPanel integration gate lifecycle', () => {
  beforeEach(() => {
    sessionMocks.continueRound.mockClear()
    sessionMocks.continueRound.mockResolvedValue(undefined)
    sessionMocks.apiFetch.mockClear()
    sessionMocks.apiFetch.mockResolvedValue(undefined)
    useAppStore.setState({
      currentSession: null,
      messages: [],
      language: 'en',
      wsConnected: true,
      wsConnect: undefined,
      readMode: false,
      agentErrors: [],
      authUser: { id: 'user-1', username: 'tester', role: 'admin', status: 'active' },
      roundWaitSeconds: -1,
    })
  })

  afterEach(() => {
    vi.useRealTimers()
  })

  it('hides stale integration gate content after the session resumes running', async () => {
    useAppStore.setState({
      currentSession: makeSession('waiting_input'),
      messages: [integrationGateMessage],
    })

    const { rerender } = render(<AnalysisPanel />)

    expect(await screen.findByText(/Stale integration direction/i)).toBeInTheDocument()

    useAppStore.setState({ currentSession: makeSession('running') })
    rerender(<AnalysisPanel />)

    await waitFor(() => {
      expect(screen.queryByText(/Stale integration direction/i)).not.toBeInTheDocument()
    })
  })

  it('answers the ordinary feedback Continue through /human-input with the displayed identity', async () => {
    useAppStore.setState({
      currentSession: makeSession('waiting_input', 'innovation'),
      messages: [integrationGateMessage, innovationWaitingSummary],
      roundWaitSeconds: -1,
    })
    // Give the dialog a published presentation so the click must carry it.
    useAppStore.getState().updateSession({
      gateProtocol: {
        gate: 'round_acceptance',
        instanceId: 'gate-r',
        mode: 'legacy',
        ready: true,
        questionRevision: 1,
        presentationRevision: 2,
      },
    })
    sessionMocks.apiFetch.mockImplementation((path: string) => {
      if (path === '/session/session-1/human-input') {
        return Promise.resolve({
          success: true,
          data: {
            answer_state: 'answer_received',
            resume_required: true,
            gate: 'round_acceptance',
            gate_instance_id: 'gate-r',
            presentation_revision: 2,
            client_request_id: 'receipt-r',
            lineage_id: 'main',
            state_version: 8,
          },
        })
      }
      return Promise.resolve(undefined)
    })

    render(<AnalysisPanel />)

    expect(await screen.findByRole('heading', { name: /Round 9 Complete/i })).toBeInTheDocument()
    expect(screen.queryByText(/Stale integration direction/i)).not.toBeInTheDocument()

    fireEvent.click(screen.getByRole('button', { name: /^Continue$/i }))

    // §7.1.1: the click is one empty-text answer, never a bare /resume.
    await waitFor(() => {
      expect(
        sessionMocks.apiFetch.mock.calls.filter(
          ([path]) => path === '/session/session-1/human-input',
        ),
      ).toHaveLength(1)
    })
    const [inputCall] = sessionMocks.apiFetch.mock.calls.filter(
      ([path]) => path === '/session/session-1/human-input',
    )
    const body = JSON.parse(String(inputCall[1].body))
    expect(body).toMatchObject({
      message: '',
      origin: 'user',
      target_agent: 'pi',
      gate_instance_id: 'gate-r',
      presentation_revision: 2,
    })
    expect(typeof body.client_request_id).toBe('string')
    expect(body.client_request_id).not.toBe('')

    // The next visual is the server's own receipt projection: the page says
    // the answer is received and starts its one consumer for that receipt.
    expect(await screen.findByText(/Answer received; continuing/i)).toBeInTheDocument()
    await waitFor(() => {
      expect(sessionMocks.resumeAnalysis).toHaveBeenCalledTimes(1)
    })
    expect(sessionMocks.resumeAnalysis).toHaveBeenCalledWith(expect.objectContaining({
      client_request_id: 'receipt-r',
      gate: 'round_acceptance',
      gate_instance_id: 'gate-r',
      presentation_revision: 2,
    }))
    expect(sessionMocks.continueRound).not.toHaveBeenCalled()
  })

  it('reconnects when the waiting badge has no locally recoverable gate payload', () => {
    const reconnect = vi.fn()
    useAppStore.setState({
      currentSession: makeSession('waiting_input', 'innovation'),
      messages: [],
      wsConnect: reconnect,
    })

    render(<AnalysisPanel />)
    fireEvent.click(screen.getByRole('button', { name: /Waiting for Input/i }))

    expect(reconnect).toHaveBeenCalledTimes(1)
  })

  it('does not answer the integration gate on the browser countdown', async () => {
    vi.useFakeTimers()
    useAppStore.setState({
      currentSession: makeSession('waiting_input'),
      messages: [integrationGateMessage],
      roundWaitSeconds: 2,
    })

    render(<AnalysisPanel />)
    await act(async () => {})
    expect(screen.getByRole('dialog', { name: /Integration Analysis/i })).toBeInTheDocument()

    await act(async () => { await vi.advanceTimersByTimeAsync(1000) })
    fireEvent.click(screen.getByRole('button', { name: /close/i }))
    expect(screen.queryByRole('dialog', { name: /Integration Analysis/i })).not.toBeInTheDocument()

    await act(async () => { await vi.advanceTimersByTimeAsync(500) })
    fireEvent.click(screen.getByRole('button', { name: /Waiting for Input/i }))
    expect(screen.getByRole('dialog', { name: /Integration Analysis/i })).toBeInTheDocument()
    await act(async () => { await vi.advanceTimersByTimeAsync(600) })

    // The legacy integration timeout is applied by the server with
    // delegated_by="timer"; the browser must not submit a user decision.
    const answerCalls = sessionMocks.apiFetch.mock.calls.filter(
      ([url]) => url === '/session/session-1/choose-direction',
    )
    expect(answerCalls).toHaveLength(0)
  })
})
