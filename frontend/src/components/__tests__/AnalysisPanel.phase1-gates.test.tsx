import { act, fireEvent, render, renderHook, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { ApiError } from '../../hooks/api/client'
import { transformEscalation } from '../../utils/transformLoadResponse'
import { AnalysisPanel } from '../AnalysisPanel'
import { SupplementaryAnalysisModal } from '../SupplementaryAnalysisModal'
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
  generateId: (() => {
    let id = 0
    return () => `test-id-${++id}`
  })(),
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

  it.each([
    ['authority_reference', 'Authorization required'], ['reserved_decision', 'Decision reserved for the PI'],
    ['future_trigger', 'Unknown trigger'], ['recovery_requires_user', 'Uncertain recovery'],
  ])('displays and answers the published human reason %s', async (code, label) => {
    const base = makeSession()
    const row = transformEscalation({
      id: 'row-1', gate: 'round_acceptance', gate_instance_id: 'gate-1', status: 'open',
      context: 'gate', category: 'judgement', mode: 'manual', question_revision: 3,
      round_number: 2, stage: 'round', cited_red_lines: [], free_text_followup_count: 0,
      mandate_version: 1, created_at: '2026-11-12T00:00:00Z',
      question: { text: 'Decide on this question', options: [{ label: 'Approve this choice', action: { action: 'continue' } }] },
      reasons: [{ code, detail: 'Review the captured reason', requires_human: true }],
    })
    useAppStore.setState({ currentSession: makeSession({
      escalations: [row], gateProtocol: { ...base.gateProtocol!, questionRevision: 3, presentationRevision: 7 },
    }), messages: [] })
    render(<AnalysisPanel />)
    expect(await screen.findByText(label, { exact: false })).toBeInTheDocument()
    const approve = screen.getByRole('button', { name: /Approve this choice/ })
    expect(approve).toBeDisabled()
    fireEvent.click(screen.getByRole('checkbox'))
    fireEvent.click(approve)
    await waitFor(() => {
      const call = sessionMocks.apiFetch.mock.calls.find(([path]) => path === '/session/session-1/escalations/row-1/answer')
      expect(call).toBeDefined()
      expect(JSON.parse(call![1].body)).toMatchObject({
        action: { action: 'continue' }, origin: 'user', expected_gate_instance_id: 'gate-1',
        expected_question_revision: 3, presentation_revision: 7, hard_wait_confirmed: true,
        client_request_id: expect.any(String),
      })
    })
  })

  it('shows the stored interpreted effect before sending its confirmation token', async () => {
    const base = makeSession()
    const source = 'Please finish this analysis'
    const projection = { token: 'proposal-A', text: source, action: { action: 'stop' },
      scope: { session_id: base.id, lineage_id: 'main', escalation_id: 'row-1', gate_instance_id: 'gate-1',
        presentation_revision: 4, question_revision: 1 } }
    sessionMocks.apiFetch.mockImplementation(async (path: string, options?: { body: string }) => {
      if (!path.endsWith('/row-1/answer')) return { success: true, data: {} }
      const body = JSON.parse(options!.body)
      return body.confirmation_token ? { success: true, data: { status: 'answered' } }
        : { success: true, data: { status: 'needs_confirmation', proposal: projection } }
    })
    useAppStore.setState({ currentSession: makeSession({ gateProtocol: { ...base.gateProtocol!, presentationRevision: 4 } }), messages: [] })
    render(<AnalysisPanel />)
    const editor = screen.getByRole('textbox', { name: /answer|reply/i })
    fireEvent.change(editor, { target: { value: source } })
    fireEvent.click(screen.getByRole('button', { name: /^Send$/ }))
    const confirm = await screen.findByRole('button', { name: 'Confirm this action' })
    expect(screen.getByText(/"action": "stop"/)).toBeInTheDocument()
    const calls = () => sessionMocks.apiFetch.mock.calls.filter(([path]) => path.endsWith('/row-1/answer'))
    expect(calls()).toHaveLength(1)
    fireEvent.click(confirm)
    await waitFor(() => expect(calls()).toHaveLength(2))
    expect(JSON.parse(calls()[1][1].body)).toMatchObject({ text: source, confirmation_token: 'proposal-A',
      expected_gate_instance_id: 'gate-1', expected_question_revision: 1, presentation_revision: 4, origin: 'user' })
    expect(JSON.parse(calls()[1][1].body)).not.toHaveProperty('action')
  })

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

  it('keeps a stale supplementary draft and requires a hard-row re-click through the escalation', async () => {
    const base = makeSession()
    const draft = 'Compare the existing evidence'
    window.sessionStorage.removeItem('scai:supplementary-draft:session-1:main:round')
    useAppStore.setState({
      currentSession: makeSession({ planFormat: 'text', escalations: [], gateProtocol: {
        ...base.gateProtocol!, mode: 'legacy', instanceId: 'round-2', presentationRevision: 4,
        presentationReady: true, waitSeconds: -1, hardWait: true,
      } }),
      messages: [waitingRound],
    })
    sessionMocks.apiFetch.mockRejectedValueOnce({
      status: 409, details: { code: 'use_escalation_answer' },
    })
    render(<AnalysisPanel />)
    fireEvent.click(await screen.findByRole('button', { name: /request more analysis/i }))
    const modal = await screen.findByRole('dialog', { name: /request supplementary analysis/i })
    fireEvent.change(within(modal).getByRole('textbox'), { target: { value: draft } })
    // The published presentation is a hard wait, so the acknowledgement is
    // part of this one click even on the legacy endpoint.
    fireEvent.click(within(modal).getByRole('checkbox'))
    fireEvent.click(within(modal).getByRole('button', { name: /^submit$/i }))
    await waitFor(() => expect(sessionMocks.loadSession).toHaveBeenCalledWith('session-1'))
    await waitFor(() => {
      expect(screen.queryByRole('dialog', { name: /request supplementary analysis/i }))
        .not.toBeInTheDocument()
    })
    const staleCalls = sessionMocks.apiFetch.mock.calls.filter(
      ([path]) => String(path).endsWith('/supplementary-analysis'),
    )
    expect(staleCalls).toHaveLength(1)
    expect(JSON.parse(staleCalls[0][1].body)).toMatchObject({
      request_text: draft,
      target: 'round',
      hard_wait_confirmed: true,
    })

    // The refreshed session now owns the question. Re-opening the input keeps
    // the draft, and the hard row requires a fresh acknowledgement.
    const row = {
      ...base.escalations![0],
      gateInstanceId: 'round-2',
      status: 'open' as const,
      hardTrigger: 'budget_cycle_exhausted',
    }
    useAppStore.setState({
      currentSession: makeSession({ planFormat: 'text', escalations: [row], gateProtocol: {
        ...base.gateProtocol!, mode: 'manual', instanceId: 'round-2', presentationRevision: 4,
        presentationReady: true,
      } }),
    })
    fireEvent.click(await screen.findByRole('button', { name: /request more analysis/i }))
    const reopened = await screen.findByRole('dialog', { name: /request supplementary analysis/i })
    expect(within(reopened).getByRole('textbox')).toHaveValue(draft)
    const submit = within(reopened).getByRole('button', { name: /^submit$/i })
    expect(submit).toBeDisabled()
    fireEvent.click(within(reopened).getByRole('checkbox'))
    expect(submit).not.toBeDisabled()
    fireEvent.click(submit)
    await waitFor(() => expect(sessionMocks.apiFetch).toHaveBeenCalledWith(
      '/session/session-1/escalations/row-1/answer',
      expect.objectContaining({
        method: 'POST',
        body: expect.stringContaining('"action":"supplementary"'),
      }),
    ))
    const answerCall = sessionMocks.apiFetch.mock.calls.find(
      ([path]) => path === '/session/session-1/escalations/row-1/answer',
    )
    expect(JSON.parse(answerCall![1].body)).toMatchObject({
      action: { action: 'supplementary', request_text: draft },
      origin: 'user',
      expected_question_revision: 1,
      expected_gate_instance_id: 'round-2',
      hard_wait_confirmed: true,
    })
    window.sessionStorage.removeItem('scai:supplementary-draft:session-1:main:round')
  })

  it('does not carry a hard-wait check from question A to question B', async () => {
    const base = makeSession()
    const draft = 'Check the new question evidence'
    const rowA = {
      ...base.escalations![0],
      id: 'row-a',
      gateInstanceId: 'gate-1',
      questionRevision: 1,
      hardTrigger: 'budget_cycle_exhausted',
    }
    useAppStore.setState({
      currentSession: makeSession({
        escalations: [rowA],
        gateProtocol: {
          ...base.gateProtocol!, mode: 'manual', gate: 'round_acceptance',
          instanceId: 'gate-1', presentationRevision: 4, presentationReady: true,
        },
      }),
      messages: [waitingRound],
      roundWaitSeconds: -1,
    })
    render(<AnalysisPanel />)
    fireEvent.click(await screen.findByRole('button', { name: /request more analysis/i }))
    const modal = await screen.findByRole('dialog', { name: /request supplementary analysis/i })
    fireEvent.change(within(modal).getByRole('textbox'), { target: { value: draft } })
    fireEvent.click(within(modal).getByRole('checkbox'))
    expect(within(modal).getByRole('checkbox')).toBeChecked()
    expect(within(modal).getByRole('button', { name: /^submit$/i })).not.toBeDisabled()

    // A live refresh publishes hard question B while the modal is still open.
    act(() => {
      useAppStore.setState({
        currentSession: makeSession({
          escalations: [{
            ...rowA,
            id: 'row-b',
            questionRevision: 2,
            hardTrigger: 'wall_clock_budget_exhausted',
          }],
          gateProtocol: {
            ...base.gateProtocol!, mode: 'manual', gate: 'round_acceptance',
            instanceId: 'gate-1', presentationRevision: 5, presentationReady: true,
          },
        }),
      })
    })

    const refreshed = screen.getByRole('dialog', { name: /request supplementary analysis/i })
    // The text belongs to the session/lineage/target and survives; the check
    // belonged to question A and is gone.
    expect(within(refreshed).getByRole('textbox')).toHaveValue(draft)
    expect(within(refreshed).getByRole('checkbox')).not.toBeChecked()
    const submitB = within(refreshed).getByRole('button', { name: /^submit$/i })
    expect(submitB).toBeDisabled()
    fireEvent.click(submitB)
    expect(sessionMocks.apiFetch).not.toHaveBeenCalled()

    fireEvent.click(within(refreshed).getByRole('checkbox'))
    expect(submitB).not.toBeDisabled()
    fireEvent.click(submitB)
    await waitFor(() => expect(sessionMocks.apiFetch).toHaveBeenCalledWith(
      '/session/session-1/escalations/row-b/answer',
      expect.objectContaining({ method: 'POST' }),
    ))
    const answerCall = sessionMocks.apiFetch.mock.calls.find(
      ([path]) => path === '/session/session-1/escalations/row-b/answer',
    )
    expect(JSON.parse(answerCall![1].body)).toMatchObject({
      action: { action: 'supplementary', request_text: draft },
      origin: 'user',
      expected_question_revision: 2,
      expected_gate_instance_id: 'gate-1',
      hard_wait_confirmed: true,
    })
  })

  it('keeps the historical one-argument callback for ordinary waits and passes true for hard waits', async () => {
    const ordinary = vi.fn().mockResolvedValue(undefined)
    const ordinaryView = render(
      <SupplementaryAnalysisModal
        language="en"
        placeholder="draft"
        onSubmit={ordinary}
        onClose={vi.fn()}
        draftKey="round"
      />,
    )
    fireEvent.change(screen.getByRole('textbox'), { target: { value: 'plain request' } })
    fireEvent.click(screen.getByRole('button', { name: /^submit$/i }))
    await waitFor(() => expect(ordinary).toHaveBeenCalledTimes(1))
    expect(ordinary.mock.calls[0]).toEqual(['plain request'])
    ordinaryView.unmount()

    const hard = vi.fn().mockResolvedValue(undefined)
    render(
      <SupplementaryAnalysisModal
        language="en"
        placeholder="draft"
        onSubmit={hard}
        hardWaitRequired
        presentationKey="row-a:gate-1:1:gate-1:4:"
        onClose={vi.fn()}
        draftKey="round"
      />,
    )
    const submit = screen.getByRole('button', { name: /^submit$/i })
    expect(submit).toBeDisabled()
    fireEvent.change(screen.getByRole('textbox'), { target: { value: 'hard request' } })
    fireEvent.click(screen.getByRole('checkbox'))
    fireEvent.click(submit)
    await waitFor(() => expect(hard).toHaveBeenCalledTimes(1))
    expect(hard.mock.calls[0]).toEqual(['hard request', true])
  })

  it('submits once for a double click while the first request is in flight', async () => {
    let release!: () => void
    const onSubmit = vi.fn(() => new Promise<void>(resolve => { release = resolve }))
    render(
      <SupplementaryAnalysisModal
        language="en"
        placeholder="draft"
        onSubmit={onSubmit}
        onClose={vi.fn()}
        draftKey="round"
      />,
    )
    fireEvent.change(screen.getByRole('textbox'), { target: { value: 'only once' } })
    const submit = screen.getByRole('button', { name: /^submit$/i })
    fireEvent.click(submit)
    fireEvent.click(submit)
    expect(onSubmit).toHaveBeenCalledTimes(1)
    await act(async () => { release() })
  })

  it('reuses one client request id for a retry and issues a new one for a new presentation', async () => {
    const base = makeSession()
    const session = makeSession({
      planFormat: 'text',
      escalations: [],
      gateProtocol: {
        ...base.gateProtocol!, mode: 'legacy', instanceId: 'round-2',
        presentationRevision: 4, presentationReady: true, waitSeconds: -1,
      },
    })
    useAppStore.setState({ currentSession: session })
    sessionMocks.apiFetch.mockResolvedValue({ success: true, data: {} })
    const options = {
      currentSession: session, wsConnected: true, wsConnect: null,
      setShowAnnotationDialog: vi.fn(), setShowPlanReviewDialog: vi.fn(),
      setShowExplorationDialog: vi.fn(), setShowIntegrationGateDialog: vi.fn(),
      setIntegrationGateData: vi.fn(), setIsSupplementaryRunning: vi.fn(),
      roundSupplementaryPendingRef: { current: false },
    }
    const { result, rerender } = renderHook(
      (props: typeof options) => useAnalysisPanelGateActions(props),
      { initialProps: options },
    )
    sessionMocks.apiFetch.mockRejectedValueOnce(new Error('network down'))
    await act(async () => {
      await expect(result.current.handleSupplementaryAnalysis('same text', 'round'))
        .rejects.toThrow('network down')
    })
    await act(async () => {
      await result.current.handleSupplementaryAnalysis('same text', 'round')
    })
    const supplementaryBodies = () => sessionMocks.apiFetch.mock.calls
      .filter(([path]) => String(path).endsWith('/supplementary-analysis'))
      .map(([, init]) => JSON.parse(init.body))
    const [first, retry] = supplementaryBodies()
    expect(first.client_request_id).toBeTruthy()
    expect(retry.client_request_id).toBe(first.client_request_id)

    const nextSession = makeSession({
      planFormat: 'text',
      escalations: [],
      gateProtocol: {
        ...base.gateProtocol!, mode: 'legacy', instanceId: 'round-2',
        presentationRevision: 5, presentationReady: true, waitSeconds: -1,
      },
    })
    useAppStore.setState({ currentSession: nextSession })
    rerender({ ...options, currentSession: nextSession })
    await act(async () => {
      await result.current.handleSupplementaryAnalysis('same text', 'round')
    })
    const third = supplementaryBodies()[2]
    expect(third.client_request_id).not.toBe(first.client_request_id)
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

/**
 * T5 §8.2: one click on the generic decision panel is one *identified* click.
 *
 * Every option and every free-text submit travels through
 * ``submitEscalationAnswer``; the id it sends must be stable for a retry of that
 * click (including after a 409 the user resolves by clicking again) and must
 * change only when the user answers a different question or different content.
 */
describe('generic decision click identity (T5 §8.2)', () => {
  beforeEach(() => {
    sessionMocks.apiFetch.mockReset()
    sessionMocks.continueRound.mockClear()
    sessionMocks.resumeAnalysis.mockClear()
    sessionMocks.loadSession.mockClear()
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

  const answerBodies = () => sessionMocks.apiFetch.mock.calls
    .filter(([path]) => String(path) === '/session/session-1/escalations/row-1/answer')
    .map(([, init]) => JSON.parse(String(init?.body ?? '{}')))

  const hookOptions = (session: Session) => ({
    currentSession: session, wsConnected: true, wsConnect: null,
    setShowAnnotationDialog: vi.fn(), setShowPlanReviewDialog: vi.fn(),
    setShowExplorationDialog: vi.fn(), setShowIntegrationGateDialog: vi.fn(),
    setIntegrationGateData: vi.fn(), setIsSupplementaryRunning: vi.fn(),
    roundSupplementaryPendingRef: { current: false },
  })

  function decisionSession(presentationRevision = 4): Session {
    const base = makeSession()
    return makeSession({
      escalations: [{
        ...base.escalations![0],
        question: {
          text: 'Continue this round?',
          options: [
            { label: 'Proceed now', action: { action: 'continue' } },
            { label: 'Stop here', action: { action: 'stop' } },
          ],
          recommended: 0,
        },
      }],
      gateProtocol: {
        ...base.gateProtocol!, presentationRevision,
        presentationReady: true, waitSeconds: -1,
      },
    })
  }

  it('sends one stable click id from a real option click and keeps it across retries', async () => {
    // No round summary message: the generic decision panel is the only surface
    // that can answer this row, so the click below is that click.
    useAppStore.setState({
      currentSession: decisionSession(), messages: [], roundWaitSeconds: -1,
    })
    sessionMocks.apiFetch
      // The first attempt is refused as stale; every later attempt loses its
      // response. Neither outcome may re-mint the click id.
      .mockRejectedValueOnce(new ApiError(409, 'stale_presentation', 'stale'))
      .mockRejectedValue(new Error('network down'))
    render(<AnalysisPanel />)

    const option = await screen.findByRole('button', { name: /^Proceed now/ })
    fireEvent.click(option)
    await waitFor(() => expect(answerBodies()).toHaveLength(1))
    const first = answerBodies()[0]
    expect(first).toMatchObject({
      action: { action: 'continue' },
      origin: 'user',
      expected_question_revision: 1,
      expected_gate_instance_id: 'gate-1',
      presentation_revision: 4,
    })
    expect(typeof first.client_request_id).toBe('string')
    expect(first.client_request_id).not.toBe('')

    // A 409 is a refusal, not a new click: the same click keeps its id.
    fireEvent.click(screen.getByRole('button', { name: /^Proceed now/ }))
    await waitFor(() => expect(answerBodies()).toHaveLength(2))
    expect(answerBodies()[1].client_request_id).toBe(first.client_request_id)

    // A lost response is retried by the same user click: same id again.
    fireEvent.click(screen.getByRole('button', { name: /^Proceed now/ }))
    await waitFor(() => expect(answerBodies()).toHaveLength(3))
    expect(answerBodies()[2].client_request_id).toBe(first.client_request_id)

    // A successor presentation is a different question and a different click.
    act(() => {
      useAppStore.setState({ currentSession: decisionSession(5) })
    })
    fireEvent.click(screen.getByRole('button', { name: /^Proceed now/ }))
    await waitFor(() => expect(answerBodies()).toHaveLength(4))
    const successor = answerBodies()[3]
    expect(successor.presentation_revision).toBe(5)
    expect(successor.client_request_id).not.toBe(first.client_request_id)
  })

  it('sends one stable click id for the free-text submit too', async () => {
    const session = decisionSession()
    useAppStore.setState({ currentSession: session })
    sessionMocks.apiFetch
      .mockRejectedValueOnce(new Error('network down'))
      .mockRejectedValueOnce(new ApiError(409, 'stale_presentation', 'stale'))
      .mockResolvedValue({ success: true, data: { status: 'answered' } })
    const { result } = renderHook(() => useAnalysisPanelGateActions(hookOptions(session)))

    await act(async () => {
      await expect(result.current.submitEscalationAnswer({ text: 'use paired samples' }))
        .rejects.toThrow('network down')
    })
    await act(async () => {
      await expect(result.current.submitEscalationAnswer({ text: 'use paired samples' }))
        .rejects.toThrow(/stale|conflict|409/i)
    })
    const [failed, refused] = answerBodies()
    expect(failed.text).toBe('use paired samples')
    expect(typeof failed.client_request_id).toBe('string')
    expect(refused.client_request_id).toBe(failed.client_request_id)

    await act(async () => {
      await result.current.submitEscalationAnswer({ text: 'drop the outliers' })
    })
    const answered = answerBodies()[2]
    expect(answered.text).toBe('drop the outliers')
    expect(answered.client_request_id).not.toBe(failed.client_request_id)
  })

  it('keeps the native plan click body and reuses its id for a retry of the same edit', async () => {
    const base = makeSession()
    const session = makeSession({
      status: 'waiting_plan_review',
      planFormat: 'text',
      escalations: [],
      gateProtocol: {
        ...base.gateProtocol!, gate: 'plan_review', presentationRevision: 3,
        planId: 'plan-9', ready: true,
      },
    })
    useAppStore.setState({ currentSession: session })
    sessionMocks.apiFetch
      .mockRejectedValueOnce(new Error('network down'))
      .mockResolvedValue({ success: true, data: {} })
    const { result } = renderHook(() => useAnalysisPanelGateActions(hookOptions(session)))

    await act(async () => {
      await expect(result.current.handlePlanModify('tighten QC'))
        .rejects.toThrow('network down')
    })
    await act(async () => {
      await result.current.handlePlanModify('tighten QC')
    })
    await act(async () => {
      await result.current.handlePlanModify('different edit')
    })
    const bodies = sessionMocks.apiFetch.mock.calls
      .filter(([path]) => String(path) === '/session/session-1/plan-review')
      .map(([, init]) => JSON.parse(String(init?.body ?? '{}')))
    expect(bodies).toHaveLength(3)
    expect(bodies[0]).toMatchObject({
      action: 'modify', user_input: 'tighten QC', origin: 'user',
      gate_instance_id: 'gate-1', presentation_revision: 3, plan_id: 'plan-9',
    })
    expect(typeof bodies[0].client_request_id).toBe('string')
    expect(bodies[1].client_request_id).toBe(bodies[0].client_request_id)
    expect(bodies[2].client_request_id).not.toBe(bodies[0].client_request_id)
  })
})
