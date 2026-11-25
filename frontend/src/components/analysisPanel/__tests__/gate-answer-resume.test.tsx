/**
 * R3 §6.4: a durably received round answer is resumed once per receipt, and a
 * refreshed page can finish the same receipt without re-submitting it.
 */
import {
  act, fireEvent, render, screen, waitFor,
} from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { ApiError } from '../../../hooks/api/client'
import { AnalysisPanel } from '../../AnalysisPanel'
import { useAppStore, type Message, type Session } from '../../../stores/appStore'

const mocks = vi.hoisted(() => ({
  apiFetch: vi.fn(),
  resumeAnalysis: vi.fn().mockResolvedValue(undefined),
  idCounter: 0,
}))

vi.mock('../../../hooks/useApi', () => ({
  apiFetch: mocks.apiFetch,
  generateId: () => {
    mocks.idCounter += 1
    return `client-request-${mocks.idCounter}`
  },
  useConfig: () => ({ checkStatus: vi.fn() }),
  useSession: () => ({
    startAnalysis: vi.fn(),
    resumeAnalysis: mocks.resumeAnalysis,
    continueRound: vi.fn().mockResolvedValue(undefined),
    pauseAnalysis: vi.fn(),
    stopAnalysis: vi.fn(),
    loadSession: vi.fn(),
  }),
  useUserConfig: () => ({
    getUserConfigStatus: vi.fn(),
    validateSavedConfig: vi.fn(),
  }),
}))

function roundSession(overrides: Partial<Session> = {}): Session {
  return {
    id: 'session-1',
    name: 'R3 round receipt',
    status: 'waiting_input',
    currentRound: 2,
    analysisPhase: 'innovation',
    createdAt: '2026-11-12T00:00:00Z',
    instruction: 'test',
    treatmentGroups: [],
    dataFiles: [],
    biochemistryIndicators: [],
    roundResults: [],
    escalations: [],
    gateProtocol: {
      gate: 'round_acceptance',
      instanceId: 'gate-r',
      mode: 'legacy',
      ready: true,
      questionRevision: 1,
      presentationRevision: 2,
    },
    ...overrides,
  }
}

function receivedSession(): Session {
  return roundSession({
    gateProtocol: {
      gate: 'round_acceptance',
      instanceId: 'gate-r',
      mode: 'legacy',
      ready: false,
      questionRevision: 1,
      presentationRevision: 2,
      answerState: 'answer_received',
      resumeRequired: true,
      clientRequestId: 'receipt-1',
      lineageId: 'main',
      stateVersion: 7,
    },
  })
}

const waitingRound: Message = {
  id: 'round-2',
  type: 'round_summary',
  agent: 'pi',
  timestamp: '2026-11-12T01:00:00Z',
  content: {
    round: 2,
    phase: 'innovation',
    status: 'waiting_input',
    summary: 'Round complete.',
    findings: [],
    data_requests: {},
    maxRounds: 3,
  },
}

function baseStore(session: Session, messages: Message[] = []): void {
  useAppStore.setState({
    currentSession: session,
    messages,
    stateVersion: 7,
    language: 'en',
    wsConnected: true,
    wsConnect: undefined,
    readMode: false,
    agentErrors: [],
    authUser: { id: 'user-1', username: 'tester', role: 'admin', status: 'active' },
    roundWaitSeconds: -1,
  })
}

describe('R3 gate answer receipt resume', () => {
  beforeEach(() => {
    mocks.apiFetch.mockReset()
    mocks.resumeAnalysis.mockReset()
    mocks.resumeAnalysis.mockResolvedValue(undefined)
    mocks.idCounter = 0
  })

  it('resumes a loaded answer-received receipt once with its identity', async () => {
    baseStore(receivedSession())
    render(<AnalysisPanel />)

    expect(await screen.findByText(/Answer received; continuing/i)).toBeInTheDocument()
    await waitFor(() => {
      expect(mocks.resumeAnalysis).toHaveBeenCalledTimes(1)
    })
    expect(mocks.resumeAnalysis).toHaveBeenCalledWith(expect.objectContaining({
      origin: 'user',
      client_request_id: 'receipt-1',
      gate: 'round_acceptance',
      gate_instance_id: 'gate-r',
      presentation_revision: 2,
      lineage_id: 'main',
    }))

    // A rerender of the same authoritative receipt must not resume again.
    act(() => {
      useAppStore.getState().updateSession({
        gateProtocol: { ...receivedSession().gateProtocol! },
      })
    })
    await act(async () => { await Promise.resolve() })
    expect(mocks.resumeAnalysis).toHaveBeenCalledTimes(1)
  })

  it('offers a manual retry when the automatic resume fails', async () => {
    mocks.resumeAnalysis.mockRejectedValueOnce(new Error('resume refused'))
    baseStore(receivedSession())
    const page = render(<AnalysisPanel />)
    await screen.findByRole('button', { name: /^Continue processing$/i })
    page.unmount()
    render(<AnalysisPanel />)
    const retry = await screen.findByRole('button', {
      name: /^Continue processing$/i,
    })
    expect(mocks.resumeAnalysis).toHaveBeenCalledTimes(1)
    fireEvent.click(retry)
    await waitFor(() => {
      expect(mocks.resumeAnalysis).toHaveBeenCalledTimes(2)
    })
  })

  it('sends client_request_id and presentation identity with round feedback', async () => {
    baseStore(roundSession(), [waitingRound])
    mocks.apiFetch.mockImplementation((path: string) => {
      if (path.includes('/gate-presentation/prepare')) {
        return Promise.resolve({
          success: true,
          data: {
            prepared: true,
            gate: 'round_acceptance',
            instance_id: 'gate-r',
            presentation_revision: 2,
            presentation_ready: true,
            state_version: 7,
          },
        })
      }
      if (path.includes('/human-input')) {
        return Promise.resolve({
          success: true,
          data: {
            answer_state: 'answer_received',
            resume_required: true,
            client_request_id: 'server-receipt-1',
            gate: 'round_acceptance',
            gate_instance_id: 'gate-r',
            presentation_revision: 2,
            state_version: 8,
          },
        })
      }
      return Promise.resolve({ success: true, data: {} })
    })

    render(<AnalysisPanel />)
    const input = await screen.findByPlaceholderText(
      /Enter additional guidance/i,
    )
    fireEvent.change(input, { target: { value: 'focus on QC' } })
    await waitFor(() => expect(screen.getByTitle('Send')).toBeEnabled())
    fireEvent.click(screen.getByTitle('Send'))

    await waitFor(() => {
      expect(mocks.apiFetch).toHaveBeenCalledWith(
        '/session/session-1/human-input',
        expect.objectContaining({ method: 'POST' }),
      )
    })
    const inputCall = mocks.apiFetch.mock.calls.find(
      ([path]) => path === '/session/session-1/human-input',
    )
    const body = JSON.parse(inputCall![1].body)
    expect(body).toMatchObject({
      message: 'focus on QC',
      origin: 'user',
      gate_instance_id: 'gate-r',
      presentation_revision: 2,
    })
    expect(typeof body.client_request_id).toBe('string')
    expect(body.client_request_id).not.toBe('')

    // The receipt is projected on the protocol and the resume hook starts the
    // one consumer without re-submitting the answer.
    await waitFor(() => {
      expect(mocks.resumeAnalysis).toHaveBeenCalledTimes(1)
    })
    expect(mocks.resumeAnalysis).toHaveBeenCalledWith(expect.objectContaining({
      client_request_id: 'server-receipt-1',
      gate_instance_id: 'gate-r',
      presentation_revision: 2,
    }))
    expect(
      mocks.apiFetch.mock.calls.filter(
        ([path]) => path === '/session/session-1/human-input',
      ),
    ).toHaveLength(1)
  })

  it('keeps the draft after a 409 and only submits when the user clicks again', async () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue({
      ok: true,
      status: 200,
      json: async () => ({ status: 'waiting_input', state_version: 7 }),
    } as unknown as Response))
    baseStore(roundSession(), [waitingRound])
    mocks.apiFetch.mockImplementation((path: string) => {
      if (path.includes('/gate-presentation/prepare')) {
        return Promise.resolve({
          success: true,
          data: {
            prepared: true,
            gate: 'round_acceptance',
            instance_id: 'gate-r',
            presentation_revision: 2,
            presentation_ready: true,
            state_version: 7,
          },
        })
      }
      if (path.includes('/human-input')) {
        return Promise.reject(new ApiError(409, 'stale_gate_instance', 'stale'))
      }
      return Promise.resolve({ success: true, data: {} })
    })

    try {
      render(<AnalysisPanel />)
      const input = await screen.findByPlaceholderText(
        /Enter additional guidance/i,
      )
      fireEvent.change(input, { target: { value: 'keep this draft' } })
      await waitFor(() => expect(screen.getByTitle('Send')).toBeEnabled())
      fireEvent.click(screen.getByTitle('Send'))

      await waitFor(() => {
        expect(
          mocks.apiFetch.mock.calls.filter(
            ([path]) => path === '/session/session-1/human-input',
          ),
        ).toHaveLength(1)
      })
      // A stale answer is never retried automatically and the draft survives.
      expect(mocks.resumeAnalysis).not.toHaveBeenCalled()
      expect(input).toHaveValue('keep this draft')
      expect(screen.getByPlaceholderText(/Enter additional guidance/i))
        .toBeInTheDocument()

      fireEvent.click(screen.getByTitle('Send'))
      await waitFor(() => {
        expect(
          mocks.apiFetch.mock.calls.filter(
            ([path]) => path === '/session/session-1/human-input',
          ),
        ).toHaveLength(2)
      })
    } finally {
      vi.unstubAllGlobals()
    }
  })
})

afterEach(() => {
  act(() => {
    useAppStore.setState({ currentSession: null, messages: [] })
  })
})
