import { act, fireEvent, render, renderHook, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { AnalysisPanel } from '../AnalysisPanel'
import { useAnalysisPanelGateActions } from '../analysisPanel/actions/useAnalysisPanelGateActions'
import { RoundFeedbackDialog } from '../RoundFeedbackDialog'
import { useAppStore, type Message, type Session } from '../../stores/appStore'

const sessionMocks = vi.hoisted(() => ({
  startAnalysis: vi.fn(),
  resumeAnalysis: vi.fn(),
  continueRound: vi.fn().mockResolvedValue(undefined),
  pauseAnalysis: vi.fn(),
  stopAnalysis: vi.fn(),
  apiFetch: vi.fn(),
  loadSession: vi.fn(),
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

function makeSession(overrides: Partial<Session> = {}): Session {
  return {
    id: 'session-1',
    name: 'Phase 1 gate',
    status: 'waiting_input',
    currentRound: 2,
    analysisPhase: 'innovation',
    createdAt: '2026-11-12T00:00:00Z',
    instruction: 'test',
    treatmentGroups: [],
    dataFiles: [],
    biochemistryIndicators: [],
    roundResults: [],
    gateProtocol: {
      gate: 'round_acceptance',
      instanceId: 'gate-1',
      mode: 'manual',
      ready: true,
      questionRevision: 1,
    },
    escalations: [{
      id: 'row-1',
      gate: 'round_acceptance',
      gateInstanceId: 'gate-1',
      roundNumber: 2,
      stage: 'round',
      question: {
        text: 'Continue?',
        options: [
          { label: 'Continue', action: { action: 'continue' } },
          { label: 'Stop', action: { action: 'stop' } },
        ],
        recommended: 0,
      },
      category: 'judgement',
      citedRedLines: [],
      status: 'open',
      freeTextFollowupCount: 0,
      mode: 'manual',
      mandateVersion: 1,
      questionRevision: 1,
      createdAt: '2026-11-12T00:00:00Z',
    }],
    ...overrides,
  }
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

describe('Phase 1 live gate consumers', () => {
  beforeEach(() => {
    sessionMocks.continueRound.mockClear()
    sessionMocks.resumeAnalysis.mockClear()
    sessionMocks.apiFetch.mockReset()
    sessionMocks.apiFetch.mockResolvedValue({
      success: true,
      data: { escalation_id: 'row-1', status: 'answered' },
    })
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

  afterEach(() => vi.useRealTimers())

  it('binds a user supplementary request to the displayed legacy round and one click', async () => {
    const base = makeSession()
    useAppStore.setState({
      currentSession: makeSession({ planFormat: 'text', escalations: [], gateProtocol: {
        ...base.gateProtocol!, mode: 'legacy', instanceId: 'round-2', presentationRevision: 4,
        presentationReady: true, waitSeconds: -1,
      } }),
      messages: [waitingRound],
    })
    render(<AnalysisPanel />)
    fireEvent.click(await screen.findByRole('button', { name: /request more analysis/i }))
    const inputs = screen.getAllByRole('textbox')
    fireEvent.change(inputs[inputs.length - 1], { target: { value: 'Compare the existing evidence' } })
    fireEvent.click(screen.getByRole('button', { name: /^submit$/i }))
    await waitFor(() => expect(sessionMocks.apiFetch.mock.calls.some(
      ([path]) => path.endsWith('/supplementary-analysis'),
    )).toBe(true))
    const requests = sessionMocks.apiFetch.mock.calls.filter(([path]) => path.endsWith('/supplementary-analysis'))
    expect(requests).toHaveLength(1)
    expect(JSON.parse(requests[0][1].body)).toMatchObject({
      request_text: 'Compare the existing evidence', target: 'round',
      gate_instance_id: 'round-2', presentation_revision: 4, client_request_id: expect.any(String),
    })
  })

  it('routes a ready round Skip to the escalation answer endpoint', async () => {
    useAppStore.setState({
      currentSession: makeSession(),
      messages: [waitingRound],
      roundWaitSeconds: 0,
    })
    render(<AnalysisPanel />)
    const continueButtons = await screen.findAllByRole('button', { name: /^Continue$/i })
    fireEvent.click(continueButtons[continueButtons.length - 1])
    await waitFor(() => {
      expect(sessionMocks.apiFetch).toHaveBeenCalledWith(
        '/session/session-1/escalations/row-1/answer',
        expect.objectContaining({
          method: 'POST',
          body: expect.stringContaining('"action":{"action":"continue"}'),
        }),
      )
    })
    const skipCall = sessionMocks.apiFetch.mock.calls.find(
      ([path]) => path === '/session/session-1/escalations/row-1/answer',
    )
    expect(JSON.parse(skipCall![1].body)).toMatchObject({
      action: { action: 'continue' },
      origin: 'user',
      expected_question_revision: 1,
      expected_gate_instance_id: 'gate-1',
    })
    expect(sessionMocks.continueRound).not.toHaveBeenCalled()
  })

  it('does not run nonlegacy local expiry even when the persisted deadline is past', async () => {
    const onSkip = vi.fn().mockResolvedValue(undefined)
    render(
      <RoundFeedbackDialog
        roundNumber={2}
        maxRounds={3}
        roundSummary={waitingRound.content as any}
        language="en"
        countdownSeconds={0}
        treatmentGroups={[]}
        onSend={vi.fn()}
        onSkip={onSkip}
        onRequestSupplementary={vi.fn()}
        autoSkipEnabled={false}
        escalation={{
          ...makeSession().escalations![0],
          deadlineAt: '2026-11-12T00:00:00Z',
        }}
      />,
    )
    await act(async () => {
      await new Promise(resolve => setTimeout(resolve, 40))
    })
    expect(onSkip).not.toHaveBeenCalled()
  })

  it('closes actionable dialogs while a nonlegacy gate is still preparing', async () => {
    useAppStore.setState({
      currentSession: makeSession({
        gateProtocol: {
          gate: 'round_acceptance',
          instanceId: 'gate-1',
          mode: 'tiered',
          ready: false,
          questionRevision: null,
        },
        escalations: [],
      }),
      messages: [waitingRound],
      roundWaitSeconds: 0,
    })
    render(<AnalysisPanel />)
    await waitFor(() => {
      expect(screen.queryByRole('button', { name: /^Continue$/i })).toBeNull()
    })
    expect(sessionMocks.continueRound).not.toHaveBeenCalled()
    expect(sessionMocks.apiFetch).not.toHaveBeenCalled()
  })

  it('shares submission authority across native plan buttons and the decision panel, hydrating REST metadata', async () => {
    const base = makeSession()
    const session = makeSession({ status: 'waiting_plan_review',
      gateProtocol: { ...base.gateProtocol!, gate: 'plan_review' },
      escalations: [{ ...base.escalations![0], gate: 'plan_review',
        question: { text: 'Approve?', options: [{ label: 'Approve', action: { action: 'approve' } }] } }],
    })
    useAppStore.setState({ currentSession: session })
    let resolve!: (value: unknown) => void
    sessionMocks.apiFetch.mockImplementation(() => new Promise(r => { resolve = r }))
    const options = { currentSession: session, wsConnected: true, wsConnect: null,
      setShowAnnotationDialog: vi.fn(), setShowPlanReviewDialog: vi.fn(),
      setShowExplorationDialog: vi.fn(), setShowIntegrationGateDialog: vi.fn(),
      setIntegrationGateData: vi.fn(), setIsSupplementaryRunning: vi.fn(),
      roundSupplementaryPendingRef: { current: false },
    }
    const { result } = renderHook(() => useAnalysisPanelGateActions(options))
    let native!: Promise<void>
    await act(async () => {
      native = result.current.handlePlanApprove()
      await expect(result.current.submitEscalationAnswer({ action: { action: 'skip' } })).rejects.toThrow('pending')
    })
    expect(sessionMocks.apiFetch).toHaveBeenCalledTimes(1)
    expect(options.setShowPlanReviewDialog).not.toHaveBeenCalled()
    await act(async () => {
      resolve({ success: true, data: { status: 'answered', decision_id: 'decision-1',
        record: { id: 'decision-1', gate: 'plan_review', actor: 'user', action: { action: 'approve' },
          round_number: 2, stage: 'full', mode: 'manual', mandate_version: 7,
          snapshot_id: 'snapshot-1', gate_instance_id: 'gate-1', timestamp: '2026-11-12T00:00:00Z' },
      } })
      await native
    })
    expect(useAppStore.getState().currentSession?.gateDecisionRecords?.[0]).toMatchObject({
      id: 'decision-1', roundNumber: 2, mandateVersion: 7, snapshotId: 'snapshot-1', gateInstanceId: 'gate-1',
    })
    expect(useAppStore.getState().currentSession?.gateProtocol?.ready).toBe(false)
    expect(options.setShowPlanReviewDialog).toHaveBeenCalledWith(false)
  })

  it('submits the plan presentation identity and explicit hard-wait confirmation', async () => {
    const base = makeSession()
    const session = makeSession({
      status: 'waiting_plan_review',
      planFormat: 'text',
      escalations: [],
      gateProtocol: {
        ...base.gateProtocol!,
        gate: 'plan_review',
        presentationRevision: 3,
        planId: 'plan-9',
        hardWait: true,
      },
    })
    useAppStore.setState({ currentSession: session })
    sessionMocks.apiFetch.mockResolvedValue({ success: true, data: {} })
    const options = { currentSession: session, wsConnected: true, wsConnect: null,
      setShowAnnotationDialog: vi.fn(), setShowPlanReviewDialog: vi.fn(),
      setShowExplorationDialog: vi.fn(), setShowIntegrationGateDialog: vi.fn(),
      setIntegrationGateData: vi.fn(), setIsSupplementaryRunning: vi.fn(),
      roundSupplementaryPendingRef: { current: false },
    }
    const { result } = renderHook(() => useAnalysisPanelGateActions(options))
    await act(async () => { await result.current.handlePlanApprove(true) })
    const call = sessionMocks.apiFetch.mock.calls.find(
      ([path]) => path === '/session/session-1/plan-review',
    )
    expect(call).toBeTruthy()
    expect(JSON.parse(call![1].body)).toMatchObject({
      action: 'approve',
      origin: 'user',
      gate_instance_id: 'gate-1',
      presentation_revision: 3,
      plan_id: 'plan-9',
      hard_wait_confirmed: true,
    })
  })

  it('disables plan actions until the presentation identity is prepared', async () => {
    sessionMocks.apiFetch.mockImplementation(() => new Promise(() => {}))
    const base = makeSession()
    const session = makeSession({
      status: 'waiting_plan_review',
      planFormat: 'text',
      escalations: [],
      gateProtocol: {
        ...base.gateProtocol!,
        gate: 'plan_review',
        mode: 'legacy',
        instanceId: 'gate-7',
        presentationRevision: 2,
        presentationReady: false,
        ready: true,
      },
    })
    useAppStore.setState({
      currentSession: session,
      messages: [{
        id: 'plan-msg-1',
        type: 'plan_review',
        agent: 'pi',
        timestamp: '2026-11-12T01:00:00Z',
        content: {
          plan: { body: 'Plan body', steps: [], key_decision_points: [] },
          phase: 'innovation',
          round: 2,
          stage: 'full',
          wait_seconds: 30,
        },
      }],
    })
    render(<AnalysisPanel />)

    expect(await screen.findByText(/Preparing this presentation/i)).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /^Approve Plan$/i })).toBeDisabled()
  })

  it('submits the hard-wait confirmation for a plan modification', async () => {
    const base = makeSession()
    const session = makeSession({
      status: 'waiting_plan_review',
      planFormat: 'text',
      escalations: [],
      gateProtocol: {
        ...base.gateProtocol!,
        gate: 'plan_review',
        presentationRevision: 4,
        planId: 'plan-10',
        hardWait: true,
      },
    })
    useAppStore.setState({ currentSession: session })
    sessionMocks.apiFetch.mockResolvedValue({ success: true, data: {} })
    const options = { currentSession: session, wsConnected: true, wsConnect: null,
      setShowAnnotationDialog: vi.fn(), setShowPlanReviewDialog: vi.fn(),
      setShowExplorationDialog: vi.fn(), setShowIntegrationGateDialog: vi.fn(),
      setIntegrationGateData: vi.fn(), setIsSupplementaryRunning: vi.fn(),
      roundSupplementaryPendingRef: { current: false },
    }
    const { result } = renderHook(() => useAnalysisPanelGateActions(options))
    await act(async () => { await result.current.handlePlanModify('tighten QC', true) })
    const call = sessionMocks.apiFetch.mock.calls.find(
      ([path]) => path === '/session/session-1/plan-review',
    )
    expect(call).toBeTruthy()
    expect(JSON.parse(call![1].body)).toMatchObject({
      action: 'modify',
      user_input: 'tighten QC',
      origin: 'user',
      gate_instance_id: 'gate-1',
      presentation_revision: 4,
      plan_id: 'plan-10',
      hard_wait_confirmed: true,
    })
  })

  it('submits a ready batch question using dispatch/review identity without a gate protocol', async () => {
    const base = makeSession()
    const session = makeSession({ planFormat: 'text', gateProtocol: undefined,
      escalations: [{ ...base.escalations![0], context: 'batch_review', gate: null,
        dispatchId: 'dispatch-1', reviewId: 'review-1',
        question: { text: 'Batch decision?', options: [{ label: 'Close this batch', action: { control_action: 'close_review', continuation: 'end_analysis' } }] } }],
      batchReviewPublic: { ready: true, escalationId: 'row-1', dispatchId: 'dispatch-1', reviewId: 'review-1' } as any,
    })
    useAppStore.setState({ currentSession: session })
    render(<AnalysisPanel />)
    fireEvent.click(await screen.findByRole('button', { name: 'Close this batch' }))
    await waitFor(() => expect(sessionMocks.apiFetch).toHaveBeenCalledWith(
      '/session/session-1/escalations/row-1/answer', expect.objectContaining({
        method: 'POST', body: expect.stringContaining('"control_action":"close_review"'),
      }),
    ))
    await waitFor(() => expect(useAppStore.getState().currentSession?.batchReviewPublic?.ready).toBe(false))
    expect(useAppStore.getState().currentSession?.escalations?.[0].status).toBe('answered')
    expect(screen.queryByRole('button', { name: 'Close this batch' })).not.toBeInTheDocument()
  })

  it('routes native plan approval to the current plan_revision question', async () => {
    const base = makeSession()
    const session = makeSession({ status: 'waiting_plan_review', planFormat: 'text',
      gateProtocol: { ...base.gateProtocol!, gate: 'plan_revision', instanceId: 'revision-gate' },
      escalations: [{ ...base.escalations![0], id: 'revision-row', gate: 'plan_revision', gateInstanceId: 'revision-gate' }],
    })
    useAppStore.setState({ currentSession: session })
    const options = { currentSession: session, wsConnected: true, wsConnect: null,
      setShowAnnotationDialog: vi.fn(), setShowPlanReviewDialog: vi.fn(),
      setShowExplorationDialog: vi.fn(), setShowIntegrationGateDialog: vi.fn(),
      setIntegrationGateData: vi.fn(), setIsSupplementaryRunning: vi.fn(),
      roundSupplementaryPendingRef: { current: false },
    }
    const { result } = renderHook(() => useAnalysisPanelGateActions(options))
    await act(async () => { await result.current.handlePlanApprove() })
    expect(sessionMocks.apiFetch).toHaveBeenCalledWith('/session/session-1/escalations/revision-row/answer',
      expect.objectContaining({ method: 'POST', body: expect.stringContaining('"action":{"action":"approve"}') }))
    const approveCall = sessionMocks.apiFetch.mock.calls.find(
      ([path]) => path === '/session/session-1/escalations/revision-row/answer',
    )
    expect(JSON.parse(approveCall![1].body)).toMatchObject({
      origin: 'user',
      expected_question_revision: 1,
      expected_gate_instance_id: 'revision-gate',
    })
  })

  it('rejects an answer from a rendered question whose revision is now stale', async () => {
    const session = makeSession()
    useAppStore.setState({ currentSession: session })
    const options = { currentSession: session, wsConnected: true, wsConnect: null,
      setShowAnnotationDialog: vi.fn(), setShowPlanReviewDialog: vi.fn(),
      setShowExplorationDialog: vi.fn(), setShowIntegrationGateDialog: vi.fn(),
      setIntegrationGateData: vi.fn(), setIsSupplementaryRunning: vi.fn(),
      roundSupplementaryPendingRef: { current: false },
    }
    const { result } = renderHook(() => useAnalysisPanelGateActions(options))
    act(() => useAppStore.setState({ currentSession: {
      ...session, escalations: session.escalations!.map(row => ({ ...row, questionRevision: 2 })),
    } }))
    await act(async () => {
      await expect(result.current.submitEscalationAnswer({ action: { action: 'continue' } }))
        .rejects.toThrow('no longer current')
    })
    expect(sessionMocks.apiFetch).not.toHaveBeenCalled()
  })

})
