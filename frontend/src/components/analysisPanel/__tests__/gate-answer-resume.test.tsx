/**
 * R3 §6.4: a durably received round answer is resumed once per receipt, and a
 * refreshed page can finish the same receipt without re-submitting it.
 */
import {
  act, fireEvent, render, renderHook, screen, waitFor,
} from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { ApiError } from '../../../hooks/api/client'
import { AnalysisPanel } from '../../AnalysisPanel'
import { useAppStore, type Message, type Session } from '../../../stores/appStore'
import { useGateAnswerResume } from '../actions/useGateAnswerResume'
import { resumeRequestBody } from '../../../utils/gatePresentation'
import { transformGateProtocol } from '../../../utils/transformLoadResponse'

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

  it('withdraws a round receipt and resubmits the retained draft on its new revision', async () => {
    baseStore(roundSession(), [waitingRound])
    const submissions: Array<{ message: string; presentation_revision: number }> = []
    let revision = 2
    mocks.apiFetch.mockImplementation(async (path: string, init?: RequestInit) => {
      const body = JSON.parse(String(init?.body ?? '{}'))
      const protocol = () => ({ gate: 'round_acceptance', instance_id: 'gate-r', mode: 'legacy',
        presentation_revision: revision, ready: true, state_version: 9 })
      if (path.endsWith('/human-input/withdraw')) {
        expect(body.presentation_revision).toBe(2)
        revision = 3
        return { success: true, data: { gate_protocol: protocol(), state_version: 9 } }
      }
      if (path.endsWith('/human-input')) {
        if (body.presentation_revision !== revision) throw new ApiError(409, 'stale_presentation', 'stale presentation')
        submissions.push(body)
        return { success: true, data: { gate: 'round_acceptance', gate_instance_id: 'gate-r',
          presentation_revision: revision, client_request_id: body.client_request_id,
          answer_state: 'answer_received', resume_required: false, state_version: revision === 2 ? 8 : 10 } }
      }
      return { success: true, data: { ...protocol(), prepared: true, presentation_ready: true } }
    })
    render(<AnalysisPanel />)
    const text = /Enter additional guidance/i
    fireEvent.change(await screen.findByPlaceholderText(text), { target: { value: 'retain this feedback' } })
    fireEvent.click(screen.getByTitle('Send'))
    fireEvent.click(await screen.findByRole('button', { name: /withdraw answer/i }))
    const reopened = await screen.findByPlaceholderText(text)
    expect(reopened).toHaveValue('retain this feedback')
    fireEvent.click(screen.getByTitle('Send'))
    await waitFor(() => expect(submissions.map(x => [x.message, x.presentation_revision])).toEqual([
      ['retain this feedback', 2], ['retain this feedback', 3],
    ]))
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

  it('keeps the draft after a 409 and only submits when the user clicks again', async () => {    vi.stubGlobal('fetch', vi.fn().mockResolvedValue({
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

  /**
   * T5 §8.1.3: a received answer (or the supplementary request that retired
   * the display) still needs one read-only prepare so the page learns from the
   * server whether a live consumer exists. No dialog is open in these cases,
   * and the refresh must run exactly once per owner/revision.
   */
  const prepareCalls = () => mocks.apiFetch.mock.calls.filter(
    ([path]) => String(path).endsWith('/gate-presentation/prepare'),
  )

  it('refreshes a received receipt once per owner/revision with no dialog open', async () => {
    baseStore(receivedSession())
    mocks.apiFetch.mockImplementation((path: string) => {
      if (String(path).endsWith('/gate-presentation/prepare')) {
        return Promise.resolve({
          success: true,
          data: {
            prepared: true,
            gate: 'round_acceptance',
            instance_id: 'gate-r',
            presentation_revision: 2,
            answer_state: 'answer_received',
            // A live consumer exists, so no Resume is needed. Only the server
            // can know that after a reload.
            resume_required: false,
            client_request_id: 'receipt-1',
            state_version: 7,
          },
        })
      }
      return Promise.resolve({ success: true, data: {} })
    })

    render(<AnalysisPanel />)

    await waitFor(() => expect(prepareCalls()).toHaveLength(1))
    await waitFor(() => {
      expect(
        useAppStore.getState().currentSession?.gateProtocol?.resumeRequired,
      ).toBe(false)
    })
    expect(
      useAppStore.getState().currentSession?.gateProtocol?.answerState,
    ).toBe('answer_received')

    // Re-projecting the same receipt is the same owner/revision: no new read.
    act(() => {
      useAppStore.getState().updateSession({
        gateProtocol: { ...receivedSession().gateProtocol! },
      })
    })
    await act(async () => { await Promise.resolve() })
    expect(prepareCalls()).toHaveLength(1)

    // A successor revision is a new owner and refreshes again.
    act(() => {
      useAppStore.getState().updateSession({
        gateProtocol: {
          ...receivedSession().gateProtocol!,
          presentationRevision: 3,
          clientRequestId: 'receipt-2',
          stateVersion: 8,
        },
      })
    })
    await waitFor(() => expect(prepareCalls()).toHaveLength(2))
  })

  it('refreshes a retired supplementary request once with no dialog open', async () => {
    baseStore(roundSession({
      gateProtocol: {
        gate: 'round_acceptance',
        instanceId: 'gate-r',
        mode: 'legacy',
        ready: false,
        questionRevision: 1,
        presentationRevision: 2,
        answerState: 'supplementary_pending',
        resumeReason: 'supplementary_pending',
        supplementaryRequestId: 'supp-1',
        resumeRequired: true,
        lineageId: 'main',
        stateVersion: 7,
      },
    }))
    mocks.apiFetch.mockImplementation((path: string) => {
      if (String(path).endsWith('/gate-presentation/prepare')) {
        return Promise.resolve({
          success: true,
          data: {
            prepared: false,
            gate: 'round_acceptance',
            instance_id: 'gate-r',
            presentation_revision: 2,
            answer_state: 'supplementary_pending',
            resume_required: true,
            supplementary_request_id: 'supp-1',
            state_version: 8,
          },
        })
      }
      return Promise.resolve({ success: true, data: {} })
    })

    render(<AnalysisPanel />)

    await waitFor(() => expect(prepareCalls()).toHaveLength(1))
    await waitFor(() => {
      expect(
        useAppStore.getState().currentSession?.gateProtocol?.stateVersion,
      ).toBe(8)
    })
    expect(
      useAppStore.getState().currentSession?.gateProtocol?.supplementaryRequestId,
    ).toBe('supp-1')
    expect(
      useAppStore.getState().currentSession?.gateProtocol?.resumeRequired,
    ).toBe(true)
    // The retired request is resumed exactly once, by its own owner.
    await waitFor(() => expect(mocks.resumeAnalysis).toHaveBeenCalledTimes(1))
    expect(mocks.resumeAnalysis).toHaveBeenCalledWith(expect.objectContaining({
      supplementary_request_id: 'supp-1',
      gate_instance_id: 'gate-r',
      presentation_revision: 2,
    }))
    expect(prepareCalls()).toHaveLength(1)
  })
})

afterEach(() => {
  act(() => {
    useAppStore.setState({ currentSession: null, messages: [] })
  })
})

describe('R4 supplementary owner resume', () => {
  /** The load body the server sends for a retired supplementary display. */
  const loadBody = {
    gate: 'round_acceptance',
    instance_id: 'gate-r',
    gate_instance_id: 'gate-r',
    presentation_revision: 3,
    mode: 'legacy',
    ready: false,
    question_revision: 1,
    resume_required: true,
    resume_reason: 'supplementary_pending',
    resume_target: { kind: 'supplementary', request_id: 'supp_r' },
    supplementary_request_id: 'supp_r',
    supplementary_phase: 'execute',
    lineage_id: 'main',
    state_version: 9,
  }

  function projectedProtocol() {
    const raw = loadBody as unknown as Parameters<typeof transformGateProtocol>[0]
    return transformGateProtocol(raw)!
  }

  function supplementarySession(
    overrides: Partial<Session> = {},
  ): Session {
    return roundSession({
      gateProtocol: projectedProtocol(),
      ...overrides,
    })
  }

  beforeEach(() => {
    useAppStore.setState({ currentSession: null, messages: [] })
  })

  it('projects the retired request from the load body and resumes it once by name', async () => {
    const protocol = projectedProtocol()
    // The production projection keeps the owner; a dropped field here is what
    // made the page unable to start the only consumer that exists (§7.2.4).
    expect(protocol).toMatchObject({
      resumeRequired: true,
      resumeReason: 'supplementary_pending',
      resumeTarget: { kind: 'supplementary', request_id: 'supp_r' },
      supplementaryRequestId: 'supp_r',
      supplementaryPhase: 'execute',
      instanceId: 'gate-r',
      presentationRevision: 3,
    })

    const session = supplementarySession()
    useAppStore.setState({ currentSession: session })
    const resumeAnalysis = vi.fn().mockResolvedValue(undefined)
    renderHook(() => useGateAnswerResume({
      currentSession: session,
      resumeAnalysis,
    }))

    await waitFor(() => expect(resumeAnalysis).toHaveBeenCalledTimes(1))
    const expectation = resumeAnalysis.mock.calls[0][0]
    // The wire body a real /resume receives: the request is the target.
    expect(resumeRequestBody(expectation)).toEqual({
      gate: 'round_acceptance',
      gate_instance_id: 'gate-r',
      presentation_revision: 3,
      lineage_id: 'main',
      supplementary_request_id: 'supp_r',
    })
    expect(resumeRequestBody(expectation)).not.toHaveProperty('client_request_id')
  })

  it('never re-resumes the same supplementary owner twice', async () => {
    const session = supplementarySession()
    useAppStore.setState({ currentSession: session })
    const resumeAnalysis = vi.fn().mockResolvedValue(undefined)
    type Props = Parameters<typeof useGateAnswerResume>[0]
    const hook = renderHook(
      (props: Props) => useGateAnswerResume(props),
      { initialProps: { currentSession: session, resumeAnalysis } as Props },
    )
    await waitFor(() => expect(resumeAnalysis).toHaveBeenCalledTimes(1))

    hook.rerender({ currentSession: { ...session }, resumeAnalysis } as Props)
    await act(async () => { await Promise.resolve() })
    expect(resumeAnalysis).toHaveBeenCalledTimes(1)
  })

  it('holds supplementary work for a user Paused session', async () => {
    const session = supplementarySession({ status: 'paused' })
    useAppStore.setState({ currentSession: session })
    const resumeAnalysis = vi.fn().mockResolvedValue(undefined)
    renderHook(() => useGateAnswerResume({
      currentSession: session,
      resumeAnalysis,
    }))
    await act(async () => { await Promise.resolve() })
    expect(resumeAnalysis).not.toHaveBeenCalled()
  })
})
