/**
 * R3 §6.3: the dialog renders exactly the presentation the server currently
 * publishes, fetches cold plan material through prepare, and submits the same
 * identity it rendered.
 */
import {
  act, fireEvent, render, screen, waitFor, within,
} from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { AnalysisPanel } from '../../AnalysisPanel'
import { PlanReviewDialog, type AnalysisPlan } from '../../PlanReviewDialog'
import { RoundFeedbackDialog } from '../../RoundFeedbackDialog'
import type { RoundSummary } from '../../../types'
import { useAppStore, type Message, type Session } from '../../../stores/appStore'

const mocks = vi.hoisted(() => ({
  apiFetch: vi.fn(),
  resumeAnalysis: vi.fn().mockResolvedValue(undefined),
  stopAnalysis: vi.fn().mockResolvedValue(undefined),
  pauseAnalysis: vi.fn().mockResolvedValue(undefined),
  generateCounter: 0,
}))

vi.mock('../../../hooks/useApi', () => ({
  apiFetch: mocks.apiFetch,
  generateId: () => {
    mocks.generateCounter += 1
    return `generated-${mocks.generateCounter}`
  },
  useConfig: () => ({ checkStatus: vi.fn() }),
  useSession: () => ({
    startAnalysis: vi.fn(),
    resumeAnalysis: mocks.resumeAnalysis,
    continueRound: vi.fn().mockResolvedValue(undefined),
    pauseAnalysis: mocks.pauseAnalysis,
    stopAnalysis: mocks.stopAnalysis,
    loadSession: vi.fn(),
  }),
  useUserConfig: () => ({
    getUserConfigStatus: vi.fn(),
    validateSavedConfig: vi.fn(),
  }),
}))

function makeSession(overrides: Partial<Session> = {}): Session {
  return {
    id: 'session-1',
    name: 'R3 plan presentation',
    status: 'waiting_plan_review',
    currentRound: 2,
    analysisPhase: 'innovation',
    planFormat: 'text',
    createdAt: '2026-11-12T00:00:00Z',
    instruction: 'test',
    treatmentGroups: [],
    dataFiles: [],
    biochemistryIndicators: [],
    roundResults: [],
    escalations: [],
    gateProtocol: {
      gate: 'plan_review',
      instanceId: 'gate-b',
      mode: 'legacy',
      ready: true,
      questionRevision: 1,
      presentationRevision: 1,
      planId: 'plan-b',
      presentationReady: false,
    },
    ...overrides,
  }
}

function plan(body: string, id: string): AnalysisPlan {
  return {
    id,
    phase: 'innovation',
    stage: 'full',
    body,
    overview: '',
    steps: [],
    key_decision_points: [],
    expected_runtime: '',
    status: 'user_reviewing',
  }
}

function oldPlanMessage(): Message {
  return {
    id: 'plan-a-message',
    type: 'plan_review',
    agent: 'pi',
    timestamp: '2026-11-12T00:01:00Z',
    content: {
      plan: plan('Old plan A body', 'plan-a'),
      phase: 'innovation',
      round: 2,
      stage: 'full',
      wait_seconds: 30,
      gate_instance_id: 'gate-a',
      presentation_revision: 3,
      plan_id: 'plan-a',
    },
  }
}

function preparedResponse(body: string, planId = 'plan-b') {
  // Canonical prepare shape: flat public identity + ``material`` body.
  return {
    success: true,
    data: {
      prepared: true,
      gate: 'plan_review',
      instance_id: 'gate-b',
      presentation_revision: 1,
      plan_id: planId,
      presentation_ready: true,
      state_version: 6,
      material: {
        plan: plan(body, planId),
        plan_id: planId,
        phase: 'innovation',
        round: 2,
        stage: 'full',
        wait_seconds: -1,
      },
    },
  }
}

function baseStore(session: Session, messages: Message[] = []): void {
  useAppStore.setState({
    currentSession: session,
    messages,
    stateVersion: 5,
    language: 'en',
    wsConnected: true,
    wsConnect: undefined,
    readMode: false,
    agentErrors: [],
    authUser: { id: 'user-1', username: 'tester', role: 'admin', status: 'active' },
    roundWaitSeconds: -1,
  })
}

describe('R3 current plan presentation', () => {
  beforeEach(() => {
    mocks.apiFetch.mockReset()
    mocks.resumeAnalysis.mockClear()
    mocks.stopAnalysis.mockClear()
    mocks.pauseAnalysis.mockClear()
    mocks.generateCounter = 0
  })

  it('explains why an offline deadline now needs a choice in the cold plan dialog', async () => {
    baseStore(makeSession(), [])
    const identity = {
      gate: 'plan_review', instance_id: 'gate-b', presentation_revision: 1,
      plan_id: 'plan-b', state_version: 6, lineage_id: 'main',
    }
    mocks.apiFetch.mockResolvedValue({ success: true, data: {
      ...identity, prepared: true, presentation_ready: true, mode: 'legacy',
      wait_seconds: -1, timing_source: 'offline_expired',
      material: { ...identity, wait_seconds: -1, timing_source: 'offline_expired',
        plan: plan('Recovered plan awaiting your choice', 'plan-b') },
    } })
    render(<AnalysisPanel />)
    expect(await screen.findByText(/offline/i)).toBeVisible()
    expect(screen.getByRole('button', { name: /^Approve Plan$/i })).toBeEnabled()
    expect(mocks.apiFetch.mock.calls.filter(([url]) => url.endsWith('/plan-review'))).toHaveLength(0)
  })

  it('keeps actions disabled while prepare is pending and enables them once the identity arrives', async () => {
    baseStore(makeSession())
    let prepareCalls = 0
    mocks.apiFetch.mockImplementation((path: string) => {
      if (path.includes('/gate-presentation/prepare')) {
        prepareCalls += 1
        if (prepareCalls === 1) {
          return Promise.resolve({
            success: true,
            data: {
              prepared: false,
              presentation_pending: true,
              retry_after_ms: 5,
              state_version: 5,
            },
          })
        }
        return Promise.resolve(preparedResponse('Prepared plan B body'))
      }
      return Promise.resolve({ success: true, data: {} })
    })

    render(<AnalysisPanel />)

    expect(await screen.findByText(/Preparing this presentation/i)).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /^Approve Plan$/i })).toBeDisabled()

    expect(await screen.findByText(/Prepared plan B body/)).toBeInTheDocument()
    await waitFor(() => {
      expect(screen.getByRole('button', { name: /^Approve Plan$/i })).toBeEnabled()
    })
  })

  it('renders and submits plan B when only an old plan A message exists', async () => {
    baseStore(makeSession(), [oldPlanMessage()])
    mocks.apiFetch.mockImplementation((path: string) => {
      if (path.includes('/gate-presentation/prepare')) {
        return Promise.resolve(preparedResponse('Current plan B body'))
      }
      return Promise.resolve({ success: true, data: {} })
    })

    render(<AnalysisPanel />)

    expect(await screen.findByText(/Current plan B body/)).toBeInTheDocument()
    expect(screen.queryByText(/Old plan A body/)).not.toBeInTheDocument()
    const approve = screen.getByRole('button', { name: /^Approve Plan$/i })
    await waitFor(() => expect(approve).toBeEnabled())
    fireEvent.click(approve)

    await waitFor(() => {
      expect(mocks.apiFetch).toHaveBeenCalledWith(
        '/session/session-1/plan-review',
        expect.objectContaining({ method: 'POST' }),
      )
    })
    const call = mocks.apiFetch.mock.calls.find(
      ([path]) => path === '/session/session-1/plan-review',
    )
    expect(JSON.parse(call![1].body)).toMatchObject({
      action: 'approve',
      origin: 'user',
      gate_instance_id: 'gate-b',
      presentation_revision: 1,
      plan_id: 'plan-b',
    })
  })

  it('uses saved plan material from prepare when the cold page has no message at all', async () => {
    baseStore(makeSession(), [])
    mocks.apiFetch.mockImplementation((path: string) => {
      if (path.includes('/gate-presentation/prepare')) {
        return Promise.resolve(preparedResponse('Cold recovered plan B body'))
      }
      return Promise.resolve({ success: true, data: {} })
    })

    render(<AnalysisPanel />)

    expect(await screen.findByText(/Cold recovered plan B body/)).toBeInTheDocument()
    await waitFor(() => {
      expect(screen.getByRole('button', { name: /^Approve Plan$/i })).toBeEnabled()
    })
  })

  it('submits a cold plan edit and starts one consumer for the saved answer', async () => {
    baseStore(makeSession())
    mocks.apiFetch.mockImplementation((path: string, init) => {
      if (path.endsWith('/gate-presentation/prepare')) {
        return Promise.resolve(preparedResponse('Cold plan to edit'))
      }
      if (path.endsWith('/plan-review')) {
        const body = JSON.parse(init.body)
        return Promise.resolve({ success: true, data: {
          gate: 'plan_review', gate_instance_id: 'gate-b', plan_id: 'plan-b', presentation_revision: 1,
          answer_state: 'answer_received', client_request_id: body.client_request_id, lineage_id: 'main',
          resume_required: true, state_version: 7,
        } })
      }
      return Promise.resolve({ success: true, data: {} })
    })
    render(<AnalysisPanel />)
    await screen.findByText('Cold plan to edit')
    const dialog = screen.getByRole('dialog')
    fireEvent.click(within(dialog).getByRole('button', { name: /^Modify$/i }))
    fireEvent.change(within(dialog).getByRole('textbox'), { target: { value: 'Use paired samples' } })
    fireEvent.click(within(dialog).getByRole('button', { name: /submit feedback/i }))
    await waitFor(() => expect(mocks.resumeAnalysis).toHaveBeenCalledTimes(1))
    const submits = mocks.apiFetch.mock.calls.filter(([path]) => path.endsWith('/plan-review'))
    expect(submits).toHaveLength(1)
    const body = JSON.parse(submits[0][1].body)
    expect(body).toMatchObject({ action: 'modify', user_input: 'Use paired samples',
      plan_id: 'plan-b', gate_instance_id: 'gate-b', presentation_revision: 1 })
    expect(body.client_request_id).toEqual(expect.any(String))
    expect(mocks.resumeAnalysis).toHaveBeenCalledWith(expect.objectContaining({
      gate: 'plan_review', gate_instance_id: 'gate-b', presentation_revision: 1,
      client_request_id: body.client_request_id, lineage_id: 'main',
    }))
  })

  it('finishes a saved cold edit when the browser reloads before sending Resume', async () => {
    const initial = makeSession()
    baseStore(makeSession({ gateProtocol: { ...initial.gateProtocol!, answerState: 'answer_received',
      ready: false, resumeRequired: true, lineageId: 'main', clientRequestId: 'edit-before-refresh',
    } }))
    render(<AnalysisPanel />)
    expect((await screen.findAllByText(/Answer received; continuing/i))[0]).toBeVisible()
    await waitFor(() => expect(mocks.resumeAnalysis).toHaveBeenCalledTimes(1))
    expect(mocks.resumeAnalysis).toHaveBeenCalledWith(expect.objectContaining({
      client_request_id: 'edit-before-refresh', gate: 'plan_review', gate_instance_id: 'gate-b',
      presentation_revision: 1,
    }))
    expect(mocks.apiFetch.mock.calls.some(([path]) => path.endsWith('/plan-review'))).toBe(false)
  })

  it('displays the saved hard trigger and advisory counts, and sends Stop from the dialog', async () => {
    baseStore(makeSession())
    const prepared = preparedResponse('Plan with declared exclusions')
    const hard = { hard_wait: true, trigger_code: 'cohort_exclusion', trigger_detail: 'The plan excludes A-7',
      sample_conflicts: [{ group: 'Control', modality: 'bulk', detected_count: 5, declared_count: 7 }] }
    mocks.apiFetch.mockResolvedValue({ ...prepared,
      data: { ...prepared.data, ...hard, material: { ...prepared.data.material, ...hard } },
    })
    render(<AnalysisPanel />)
    const dialog = within(await screen.findByRole('dialog', { name: /plan review/i }))
    expect(await dialog.findByText('The plan excludes A-7')).toBeVisible()
    expect(dialog.getByText(/Control.*bulk.*5.*7/)).toBeVisible()
    expect(dialog.getByText(/can still approve/i)).toBeVisible()
    fireEvent.click(dialog.getByRole('button', { name: /stop.*summarize/i }))
    await waitFor(() => expect(mocks.stopAnalysis).toHaveBeenCalledWith('summarize'))
    expect(mocks.apiFetch.mock.calls.some(([url]) => url.endsWith('/plan-review'))).toBe(false)
  })

  it('routes the open plan dialog Pause and Resume controls to the session lifecycle', async () => {
    baseStore(makeSession())
    const prepared = preparedResponse('Finite plan timer')
    mocks.apiFetch.mockResolvedValue({ ...prepared, data: { ...prepared.data, wait_seconds: 30,
      material: { ...prepared.data.material, wait_seconds: 30 } } })
    render(<AnalysisPanel />)
    const dialog = within(await screen.findByRole('dialog', { name: /plan review/i }))
    await dialog.findByText('Finite plan timer')
    fireEvent.click(dialog.getByRole('button', { name: /^pause$/i }))
    await waitFor(() => expect(mocks.pauseAnalysis).toHaveBeenCalledTimes(1))
    act(() => useAppStore.getState().updateSession({ status: 'paused' }))
    fireEvent.click(await dialog.findByRole('button', { name: /^resume$/i }))
    await waitFor(() => expect(mocks.resumeAnalysis).toHaveBeenCalledTimes(1))
  })

  it('waits for the displayed revision when the session summary only has the reusable plan ID', async () => {
    baseStore(makeSession({
      currentPlan: { id: 'plan-b', stage: 'full', status: 'user_reviewing', body: 'Earlier text under the same ID' },
    }), [])
    let resolvePrepare!: (value: unknown) => void
    mocks.apiFetch.mockReturnValue(new Promise(resolve => { resolvePrepare = resolve }))
    render(<AnalysisPanel />)
    const dialog = () => within(screen.getByRole('dialog', { name: /plan review/i }))
    expect(dialog().queryByText('Earlier text under the same ID')).not.toBeInTheDocument()
    expect(dialog().getByRole('button', { name: /approve/i })).toBeDisabled()
    await act(async () => { resolvePrepare(preparedResponse('Confirmed revision B text')) })
    expect(await dialog().findByText(/Confirmed revision B text/)).toBeVisible()
  })
})

describe('R3 hard-wait confirmation binding', () => {
  beforeEach(() => {
    useAppStore.setState({ language: 'en' })
  })

  it('resets the plan checkbox when the presentation identity changes', async () => {
    const props = {
      open: true,
      plan: plan('Plan body', 'plan-1'),
      dialogueHtml: '',
      phase: 'innovation',
      round: 2,
      stage: 'full',
      countdownSeconds: -1,
      hardWait: true,
      onApprove: vi.fn().mockResolvedValue(undefined),
      onSkip: vi.fn().mockResolvedValue(undefined),
      onModify: vi.fn().mockResolvedValue(undefined),
      presentationIdentityKey: 'gate-a:1',
    }
    const { rerender } = render(<PlanReviewDialog {...props} />)
    const checkbox = screen.getByRole('checkbox')
    fireEvent.click(checkbox)
    expect(checkbox).toBeChecked()

    rerender(
      <PlanReviewDialog
        {...props}
        plan={plan('Revised plan body', 'plan-2')}
        presentationIdentityKey="gate-b:1"
      />,
    )
    expect(screen.getByRole('checkbox')).not.toBeChecked()
  })

  it('freezes a finite clock on server Pause and resumes from its three saved seconds', async () => {
    vi.useFakeTimers()
    try {
      const props = { open: true, plan: plan('Timed', 'plan-b'), dialogueHtml: '', phase: 'innovation',
        round: 2, stage: 'full', countdownSeconds: 5, onApprove: vi.fn(), onModify: vi.fn(),
        onSkip: vi.fn().mockResolvedValue(undefined), presentationIdentityKey: 'gate-b:1' }
      const { rerender } = render(<PlanReviewDialog {...props} />)
      act(() => vi.advanceTimersByTime(2000))
      expect(screen.getByText('0:03')).toBeVisible()
      rerender(<PlanReviewDialog {...props} countdownSeconds={3} paused />)
      act(() => vi.advanceTimersByTime(6000))
      expect(screen.getByText('0:03')).toBeVisible()
      expect(props.onSkip).not.toHaveBeenCalled()
      rerender(<PlanReviewDialog {...props} countdownSeconds={3} />)
      act(() => vi.advanceTimersByTime(2000))
      expect(screen.getByText('0:01')).toBeVisible()
      act(() => vi.advanceTimersByTime(1000))
      expect(props.onSkip).toHaveBeenCalledTimes(1)
      expect(props.onSkip).toHaveBeenCalledWith('client_countdown')
    } finally {
      vi.useRealTimers()
    }
  })

  it('resets the round checkbox when the presentation identity changes', async () => {
    const props = {
      roundNumber: 2,
      maxRounds: 3,
      roundSummary: {} as RoundSummary,
      language: 'en' as const,
      countdownSeconds: -1,
      treatmentGroups: [],
      onSend: vi.fn().mockResolvedValue(undefined),
      onSkip: vi.fn().mockResolvedValue(undefined),
      onRequestSupplementary: vi.fn().mockResolvedValue(undefined),
      hardWait: true,
      presentationIdentityKey: 'round-gate-a:1',
    }
    const { rerender } = render(<RoundFeedbackDialog {...props} />)
    fireEvent.click(screen.getByRole('checkbox'))
    expect(screen.getByRole('checkbox')).toBeChecked()

    rerender(
      <RoundFeedbackDialog
        {...props}
        presentationIdentityKey="round-gate-b:1"
      />,
    )
    expect(screen.getByRole('checkbox')).not.toBeChecked()
  })
})

afterEach(() => {
  act(() => {
    useAppStore.setState({ currentSession: null, messages: [] })
  })
})
