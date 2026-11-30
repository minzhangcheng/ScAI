import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import { beforeEach, expect, it, vi } from 'vitest'
import { useAppStore } from '../../../stores/appStore'
import type { EscalationRequest, Session } from '../../../stores/domain'
import { RoundFeedbackDialog } from '../../RoundFeedbackDialog'
import { ExtendDeadlineButton } from '../../ExtendDeadlineButton'
import { NeedsDecisionPanel } from '../NeedsDecisionPanel'

const request = vi.hoisted(() => vi.fn())
vi.mock('../../../hooks/api/client', async original => ({
  ...(await original<typeof import('../../../hooks/api/client')>()), apiFetch: request,
}))

function makeSession(): Session {
  return {
    id: 'test', name: 'Test', status: 'waiting_input', planFormat: 'text', currentRound: 1,
    instruction: '', treatmentGroups: [], dataFiles: [], biochemistryIndicators: [], roundResults: [],
    createdAt: '', gateProtocol: { gate: 'round_acceptance', mode: 'legacy', instanceId: 'g',
      ready: true, presentationReady: true, presentationRevision: 2, questionRevision: 1,
      deadlineAt: new Date(Date.now() + 60000).toISOString(), waitSeconds: 60 },
  }
}

beforeEach(() => { request.mockReset(); useAppStore.setState({ currentSession: null }) })

it('retries one native click with its displayed revision and accepts the server deadline', async () => {
  const session = makeSession()
  const extended = new Date(Date.now() + 130000).toISOString()
  useAppStore.setState({ currentSession: session })
  request.mockRejectedValueOnce(new Error('Disconnected')).mockResolvedValue({ success: true, data: { deadline_at: extended } })
  render(<ExtendDeadlineButton gate="round_acceptance" language="zh" />)
  const extend = screen.getByRole('button', { name: '延长截止时间' })
  fireEvent.click(extend)
  expect(await screen.findByRole('alert')).toHaveTextContent('Disconnected')
  fireEvent.click(extend)
  await waitFor(() => expect(useAppStore.getState().currentSession?.gateProtocol?.deadlineAt).toBe(extended))
  expect(request.mock.calls[0][0]).toBe('/session/test/deadline/extend')
  const bodies = request.mock.calls.map(([, options]) => JSON.parse(options.body))
  expect(bodies[0]).toEqual(bodies[1])
  expect(bodies[0]).toEqual({ observed_deadline: session.gateProtocol!.deadlineAt, gate: 'round_acceptance', gate_instance_id: 'g', presentation_revision: 2, client_request_id: expect.any(String) })
})

it('keeps the open text draft across a confirmed row extension', async () => {
  const session = makeSession()
  const row: EscalationRequest = {
    id: 'r', gate: 'round_acceptance', gateInstanceId: 'g', roundNumber: 1, stage: 'round',
    status: 'open', questionRevision: 1, freeTextFollowupCount: 0, mandateVersion: 1,
    mode: 'tiered', createdAt: '', category: 'judgement', citedRedLines: [],
    deadlineAt: session.gateProtocol!.deadlineAt,
    question: { text: 'Review round?', options: [{ label: 'Continue', action: { action: 'continue' } }] },
  }
  useAppStore.setState({ currentSession: { ...session, escalations: [row] } })
  function Panel() {
    const current = useAppStore(state => state.currentSession)
    return <NeedsDecisionPanel session={current} onTextAnswer={vi.fn()} onAnswer={vi.fn()} onReview={vi.fn()} />
  }
  const extended = new Date(Date.now() + 120000).toISOString()
  request.mockResolvedValue({ success: true, data: { deadline_at: extended } })
  render(<Panel />)
  const draft = screen.getByRole('textbox')
  fireEvent.change(draft, { target: { value: 'Keep paired sample QC' } })
  expect(request).not.toHaveBeenCalled()
  fireEvent.click(screen.getByRole('button', { name: 'Extend deadline' }))
  await waitFor(() => expect(useAppStore.getState().currentSession?.escalations?.[0].deadlineAt).toBe(extended))
  expect(draft).toHaveValue('Keep paired sample QC')
  expect(JSON.parse(request.mock.calls[0][1].body)).toMatchObject({ escalation_id: 'r', question_revision: 1, gate_instance_id: 'g', presentation_revision: 2 })
})

it('renders the actual run-budget question and options in Chinese', () => {
  const session = makeSession()
  const row: EscalationRequest = {
    id: 'budget', context: 'gate', subcontext: 'run_budget', publicationReady: true,
    gate: 'round_acceptance', gateInstanceId: 'budget-1', roundNumber: 1, stage: 'round', status: 'open',
    questionRevision: 1, freeTextFollowupCount: 0, mandateVersion: 1, mode: 'manual', createdAt: '',
    category: 'hard', citedRedLines: [], hardTrigger: 'run_budget_exhausted',
    question: { text: 'The run budget prevents admitting this next direction round. Choose how to proceed.',
      options: [{ label: 'Extend direction rounds by one', action: { action: 'extend_run_budget' } }] },
  }
  render(<NeedsDecisionPanel session={{ ...session, escalations: [row] }} language="zh" onAnswer={vi.fn()} onReview={vi.fn()} />)
  expect(screen.getByText(/当前运行预算不足/)).toBeInTheDocument()
  expect(screen.getByRole('button', { name: /增加一轮研究方向分析/ })).toBeInTheDocument()
  expect(screen.queryByRole('button', { name: '延长截止时间' })).not.toBeInTheDocument()
})


it('extends a native round with the typed feedback and original attached file intact', async () => {
  const session = makeSession()
  useAppStore.setState({ currentSession: session })
  const file = new File(['QC note'], 'paired-samples.txt', { type: 'text/plain' })
  const onDraftChange = vi.fn()
  function Dialog() {
    const deadline = useAppStore(state => state.currentSession?.gateProtocol?.deadlineAt)
    return <RoundFeedbackDialog roundNumber={1} maxRounds={2} language="en"
      roundSummary={{ round: 1, status: 'waiting_input', phase: 'innovation', summary: 'QC complete',
        findings: [], dataRequests: { pathology: [], biochemistry: [], other: [] }, integrationCandidates: [] }}
      countdownSeconds={Math.ceil((Date.parse(deadline!) - Date.now()) / 1000)}
      treatmentGroups={[]} onSend={vi.fn()} onSkip={vi.fn()} onRequestSupplementary={vi.fn()} onDraftChange={onDraftChange} />
  }
  const view = render(<Dialog />)
  const editor = screen.getByRole('textbox')
  fireEvent.change(editor, { target: { value: 'QC instructions' } })
  fireEvent.change(view.container.querySelector('input[type=file]')!, { target: { files: [file] } })
  expect(request).not.toHaveBeenCalled()
  const extended = new Date(Date.now() + 120000).toISOString()
  request.mockResolvedValue({ success: true, data: { deadline_at: extended } })
  fireEvent.click(screen.getByRole('button', { name: 'Extend deadline' }))
  await waitFor(() => expect(useAppStore.getState().currentSession?.gateProtocol?.deadlineAt).toBe(extended))
  expect(editor).toHaveValue('QC instructions')
  const draft = onDraftChange.mock.calls.at(-1)?.[0]
  expect(draft.message).toBe('QC instructions')
  expect(draft.files[0].file).toBe(file)
})
