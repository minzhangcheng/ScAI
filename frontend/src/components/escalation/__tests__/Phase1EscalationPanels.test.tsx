import { act, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import type { EscalationRequest, GateDecisionRecord, Session } from '../../../stores/domain'
import { DecisionLogPanel } from '../DecisionLogPanel'
import { MandateDialog } from '../MandateDialog'
import { NeedsDecisionPanel } from '../NeedsDecisionPanel'

const apiMocks = vi.hoisted(() => ({
  apiFetch: vi.fn(),
  restoreSnapshot: vi.fn(),
  getRestoreStatus: vi.fn(),
}))

vi.mock('../../../hooks/useApi', () => ({ apiFetch: apiMocks.apiFetch }))
vi.mock('../../../hooks/api/snapshots', () => ({
  restoreSnapshot: apiMocks.restoreSnapshot,
  getRestoreStatus: apiMocks.getRestoreStatus,
}))

const escalation: EscalationRequest = {
  id: 'row-1',
  gate: 'round_acceptance',
  gateInstanceId: 'gate-1',
  roundNumber: 2,
  stage: 'round',
  question: {
    text: 'Continue this direction?',
    options: [
      { label: 'Continue', action: { action: 'continue' } },
      { label: 'Stop', action: { action: 'stop' } },
    ],
    recommended: 1,
    whyAsking: 'Coverage is complete.',
    impactIfWrong: 'A wrong stop wastes evidence.',
  },
  category: 'hard',
  citedRedLines: [],
  status: 'open',
  freeTextFollowupCount: 0,
  mode: 'manual',
  mandateVersion: 3,
  questionRevision: 1,
  createdAt: '2026-11-12T00:00:00Z',
}

const batchEscalation: EscalationRequest = {
  ...escalation,
  context: 'batch_review',
  gate: null,
  gateInstanceId: 'batch:dispatch-1:review-1',
  dispatchId: 'dispatch-1',
  reviewId: 'review-1',
  category: 'judgement',
  timeoutSource: 'round_wait',
  timeoutSeconds: 45,
  capturedRoundWaitSeconds: 45,
}

function batchSession(
  overrides: Partial<EscalationRequest> = {},
  sessionOverrides: Partial<Session> = {},
): Session {
  const row = { ...batchEscalation, ...overrides }
  return session({
    escalations: [row],
    batchReviewPublic: {
      ready: true,
      escalationId: row.id,
      gateInstanceId: row.gateInstanceId,
      dispatchId: row.dispatchId ?? 'dispatch-1',
      reviewId: row.reviewId ?? 'review-1',
      roundNumber: row.roundNumber,
      stage: row.stage,
      status: 'open',
      questionRevision: row.questionRevision,
      question: row.question,
    },
    ...sessionOverrides,
  })
}

function session(overrides: Partial<Session> = {}): Session {
  return {
    id: 'session-1',
    name: 'Phase 1',
    status: 'waiting_input',
    currentRound: 2,
    createdAt: '2026-11-12T00:00:00Z',
    instruction: 'Study X',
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
    ...overrides,
  }
}

describe('NeedsDecisionPanel', () => {
  it('waits for durable publication of host budget questions', () => {
    const row: EscalationRequest = { ...escalation, context: 'gate', subcontext: 'run_budget' }
    const props = { onAnswer: vi.fn(), onReview: vi.fn() }
    const view = render(<NeedsDecisionPanel {...props} session={session({ escalations: [row] })} />)
    expect(screen.queryByText('Continue this direction?')).not.toBeInTheDocument()
    view.rerender(<NeedsDecisionPanel {...props} session={session({ escalations: [{ ...row, publicationReady: true }] })} />)
    expect(screen.getByText('Continue this direction?')).toBeInTheDocument()
  })

  it('renders the open question and posts listed actions', async () => {
    const onAnswer = vi.fn().mockResolvedValue(undefined)
    render(
      <NeedsDecisionPanel
        session={session({ escalations: [escalation] })}
        onAnswer={onAnswer}
        onReview={vi.fn()}
      />,
    )
    expect(screen.getByText('Continue this direction?')).toBeInTheDocument()
    expect(screen.getByText(/Host hard trigger/)).toBeInTheDocument()
    expect(screen.getByText(/Coverage is complete/)).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /^Stop/ })).toHaveTextContent('★')
    const continueButton = screen.getByRole('button', { name: /^Continue/ })
    expect(continueButton).toBeDisabled()
    fireEvent.click(screen.getByRole('checkbox'))
    fireEvent.click(continueButton)
    await waitFor(() => {
      expect(onAnswer).toHaveBeenCalledWith({ action: 'continue' }, true)
    })
  })

  it('renders the exact ready mid-batch park actions without a gate protocol', async () => {
    const onAnswer = vi.fn().mockResolvedValue(undefined)
    const midEscalation: EscalationRequest = {
      ...escalation,
      id: 'mid-row-1',
      context: 'mid_batch',
      gate: null,
      gateInstanceId: null,
      dispatchId: 'dispatch-1',
      stage: 'stage1',
      category: 'judgement',
      question: {
        text: 'Which bounded method should this batch use?',
        options: [
          { label: 'Approve bounded method', action: { guidance: 'use method A' } },
          { label: 'Stop and report', action: { guidance: 'stop' } },
        ],
        recommended: null,
        whyAsking: 'The executor reached a PI decision boundary.',
        impactIfWrong: 'The wrong guidance changes this batch only.',
      },
      status: 'open',
      questionRevision: 1,
    }
    render(
      <NeedsDecisionPanel
        session={session({
          escalations: [midEscalation],
          gateProtocol: { gate: null, instanceId: null, mode: null, ready: false, questionRevision: null },
          midBatchPublic: {
            ready: true,
            escalationId: 'mid-row-1',
            parkId: 'park-1',
            dispatchId: 'dispatch-1',
            roundNumber: 2,
            stage: 'stage1',
            status: 'open',
            parkStatus: 'pending',
            questionRevision: 1,
            questionDigest: 'digest',
            question: midEscalation.question,
          },
        })}
        onAnswer={onAnswer}
        onReview={vi.fn()}
      />,
    )
    expect(screen.queryByRole('button', { name: /Review decision/ })).toBeNull()
    fireEvent.click(screen.getByRole('button', { name: 'Approve bounded method' }))
    await waitFor(() => {
      expect(onAnswer).toHaveBeenCalledWith({ guidance: 'use method A' })
    })
  })

  it('submits free text and shows a pending follow-up', async () => {
    const onTextAnswer = vi.fn().mockResolvedValue(undefined)
    render(
      <NeedsDecisionPanel
        session={session({
          escalations: [{
            ...escalation,
            followupQuestion: 'Which direction did you mean?',
          }],
        })}
        onAnswer={vi.fn()}
        onTextAnswer={onTextAnswer}
        onReview={vi.fn()}
      />,
    )
    expect(screen.getByText('Which direction did you mean?')).toBeInTheDocument()
    fireEvent.change(screen.getByLabelText('Text answer'), {
      target: { value: 'direction A' },
    })
    expect(screen.getByRole('button', { name: 'Send' })).toBeDisabled()
    fireEvent.click(screen.getByRole('checkbox'))
    fireEvent.click(screen.getByRole('button', { name: 'Send' }))
    await waitFor(() => {
      expect(onTextAnswer).toHaveBeenCalledWith('direction A', true)
    })
  })

  it('renders nothing without an open decision', () => {
    const { container } = render(
      <NeedsDecisionPanel
        session={session({ escalations: [{ ...escalation, status: 'answered' }] })}
        onAnswer={vi.fn()}
        onReview={vi.fn()}
      />,
    )
    expect(container).toBeEmptyDOMElement()
  })

  it('stays hidden for a stale instance or before durable readiness', () => {
    for (const gateProtocol of [
      {
        gate: 'round_acceptance', instanceId: 'other', mode: 'manual',
        ready: true, questionRevision: 1,
      },
      {
        gate: 'round_acceptance', instanceId: 'gate-1', mode: 'manual',
        ready: false, questionRevision: null,
      },
    ] as const) {
      const { container } = render(
        <NeedsDecisionPanel
          session={session({
            escalations: [escalation],
            gateProtocol: gateProtocol as any,
          })}
          onAnswer={vi.fn()}
          onReview={vi.fn()}
        />,
      )
      expect(container).toBeEmptyDOMElement()
    }
  })

  it('guards double submission and keeps text after a rejected answer', async () => {
    let reject: (reason: unknown) => void = () => undefined
    const onTextAnswer = vi.fn().mockImplementation(
      () => new Promise<void>((_, fail) => { reject = fail }),
    )
    render(
      <NeedsDecisionPanel
        session={session({ escalations: [escalation] })}
        onAnswer={vi.fn()}
        onTextAnswer={onTextAnswer}
        onReview={vi.fn()}
      />,
    )
    const input = screen.getByLabelText('Text answer')
    fireEvent.change(input, { target: { value: 'keep this' } })
    fireEvent.click(screen.getByRole('checkbox'))
    const send = screen.getByRole('button', { name: 'Send' })
    fireEvent.click(send)
    fireEvent.click(send)
    expect(onTextAnswer).toHaveBeenCalledTimes(1)
    await act(async () => {
      reject(new Error('503 unavailable'))
    })
    expect(await screen.findByRole('alert')).toHaveTextContent('503 unavailable')
    expect(input).toHaveValue('keep this')
  })

  it('forwards hard wait confirmation for free text and hints to use option buttons', async () => {
    const onTextAnswer = vi.fn().mockRejectedValue(new Error('hard_wait_confirmation_required'))
    const planRow: EscalationRequest = {
      ...escalation,
      id: 'plan-row-text-1',
      gate: 'plan_review',
      question: {
        text: 'Approve this plan?',
        options: [
          { label: 'Approve the plan', action: { action: 'approve' } },
          { label: 'Skip review', action: { action: 'skip' } },
        ],
        recommended: 0,
      },
    }
    render(
      <NeedsDecisionPanel
        session={session({
          escalations: [planRow],
          gateProtocol: {
            gate: 'plan_review',
            instanceId: 'gate-1',
            mode: 'manual',
            ready: true,
            questionRevision: 1,
            hardWait: true,
            presentationRevision: 1,
          } as any,
        })}
        onAnswer={vi.fn()}
        onTextAnswer={onTextAnswer}
        onReview={vi.fn()}
      />,
    )
    expect(screen.getByTestId('hard-wait-use-option')).toHaveTextContent(/option buttons/i)
    expect(screen.queryByRole('button', { name: 'Skip review' })).toBeNull()
    fireEvent.click(screen.getByRole('checkbox'))
    const input = screen.getByLabelText('Text answer')
    fireEvent.change(input, { target: { value: 'approve it' } })
    fireEvent.click(screen.getByRole('button', { name: 'Send' }))
    await waitFor(() => {
      expect(onTextAnswer).toHaveBeenCalledWith('approve it', true)
    })
    expect(await screen.findByRole('alert')).toHaveTextContent('hard_wait_confirmation_required')
    expect(input).toHaveValue('approve it')
  })

  it.each(['resolve', 'reject'])('ignores a late %s after switching sessions', async outcome => {
    let resolve!: () => void
    let reject!: (error: Error) => void
    const answer = vi.fn(() => new Promise<void>((ok, fail) => { resolve = ok; reject = fail }))
    const props = { onAnswer: vi.fn(), onTextAnswer: answer, onReview: vi.fn() }
    const { rerender } = render(<NeedsDecisionPanel {...props} session={session({ escalations: [escalation] })} />)
    fireEvent.change(screen.getByLabelText('Text answer'), { target: { value: 'old input' } })
    fireEvent.click(screen.getByRole('checkbox'))
    fireEvent.click(screen.getByRole('button', { name: 'Send' }))
    rerender(<NeedsDecisionPanel {...props} session={session({ id: 'session-2', escalations: [escalation] })} />)
    expect(screen.getByLabelText('Text answer')).toHaveValue('')
    expect(screen.getByRole('checkbox')).not.toBeChecked()
    fireEvent.change(screen.getByLabelText('Text answer'), { target: { value: 'new input' } })
    fireEvent.click(screen.getByRole('checkbox'))
    await act(async () => { if (outcome === 'resolve') resolve(); else reject(new Error('old failure')) })
    expect(screen.getByLabelText('Text answer')).toHaveValue('new input')
    expect(screen.queryByRole('alert')).toBeNull()
    expect(screen.getByRole('button', { name: 'Send' })).toBeEnabled()
  })

  it('ticks the persisted countdown without submitting locally', async () => {
    vi.useFakeTimers()
    vi.setSystemTime(new Date('2026-11-12T00:00:00Z'))
    const onAnswer = vi.fn()
    render(
      <NeedsDecisionPanel
        session={session({
          escalations: [{
            ...escalation,
            deadlineAt: '2026-11-12T00:00:03Z',
          }],
        })}
        onAnswer={onAnswer}
        onReview={vi.fn()}
      />,
    )
    expect(screen.getByText('0:03')).toBeInTheDocument()
    await act(async () => {
      vi.advanceTimersByTime(1100)
    })
    expect(screen.getByText('0:02')).toBeInTheDocument()
    expect(onAnswer).not.toHaveBeenCalled()
    vi.useRealTimers()
  })

  it('hides the skip option and requires confirmation for a plan hard row', async () => {
    const onAnswer = vi.fn().mockResolvedValue(undefined)
    const planRow: EscalationRequest = {
      ...escalation,
      id: 'plan-row-1',
      gate: 'plan_review',
      question: {
        text: 'Approve this plan?',
        options: [
          { label: 'Approve the plan', action: { action: 'approve' } },
          { label: 'Skip review', action: { action: 'skip' } },
        ],
        recommended: 0,
      },
    }
    render(
      <NeedsDecisionPanel
        session={session({
          escalations: [planRow],
          gateProtocol: {
            gate: 'plan_review', instanceId: 'gate-1', mode: 'manual',
            ready: true, questionRevision: 1, hardWait: true,
          },
        })}
        onAnswer={onAnswer}
        onReview={vi.fn()}
      />,
    )
    expect(screen.queryByRole('button', { name: /Skip review/ })).toBeNull()
    const approve = screen.getByRole('button', { name: /Approve the plan/ })
    expect(approve).toBeDisabled()
    fireEvent.click(screen.getByRole('checkbox'))
    fireEvent.click(approve)
    await waitFor(() => {
      expect(onAnswer).toHaveBeenCalledWith({ action: 'approve' }, true)
    })
  })

  it('requires confirmation when the published protocol is a hard wait', async () => {
    const onAnswer = vi.fn().mockResolvedValue(undefined)
    const judgementRow: EscalationRequest = {
      ...escalation,
      category: 'judgement',
      question: {
        text: 'Accept the labels?',
        options: [{ label: 'Accept labels', action: { action: 'confirm' } }],
      },
    }
    render(
      <NeedsDecisionPanel
        session={session({
          escalations: [judgementRow],
          gateProtocol: {
            gate: 'round_acceptance', instanceId: 'gate-1', mode: 'manual',
            ready: true, questionRevision: 1, hardWait: true,
          },
        })}
        onAnswer={onAnswer}
        onReview={vi.fn()}
      />,
    )
    const accept = screen.getByRole('button', { name: /Accept labels/ })
    expect(accept).toBeDisabled()
    fireEvent.click(screen.getByRole('checkbox'))
    fireEvent.click(accept)
    await waitFor(() => {
      expect(onAnswer).toHaveBeenCalledWith({ action: 'confirm' }, true)
    })
  })

  it.each([
    ['en', 'round_wait', 45, 'review-boundary round wait · configured wait: 45s'],
    ['en', 'round_wait', 0, 'review-boundary round wait · configured wait: 0s'],
    ['zh', 'round_wait', -1, '评审开始时捕获的轮次等待 · 不会自动决定'],
    ['en', 'soft', 30, 'mandate soft limit · configured wait: 30s'],
    ['zh', 'soft', 30, '任务书软性时限 · 原定等待 30 秒'],
    ['en', null, null, 'No automatic timer'],
  ] as const)('shows the captured %s timer %s (%s)', (language, timeoutSource, timeoutSeconds, text) => {
    const data = batchSession({ timeoutSource, timeoutSeconds, capturedRoundWaitSeconds: null })
    render(<NeedsDecisionPanel session={data} language={language} onAnswer={vi.fn()} onReview={vi.fn()} />)
    expect(screen.getByTestId('batch-review-timer')).toHaveTextContent(text)
  })

  it('keeps a historical deadline visible when its original duration was not recorded', () => {
    const data = batchSession({
      timeoutSource: null, timeoutSeconds: null, capturedRoundWaitSeconds: null,
      deadlineAt: new Date(Date.now() + 45_000).toISOString(),
    })
    render(<NeedsDecisionPanel session={data} onAnswer={vi.fn()} onReview={vi.fn()} />)
    expect(screen.getByTestId('batch-review-timer')).toHaveTextContent('original wait duration not recorded')
  })

  it('describes the pause separately from the captured duration', () => {
    const data = batchSession({ timeoutSource: 'soft', timeoutSeconds: 12 }, { status: 'paused' })
    render(<NeedsDecisionPanel session={data} onAnswer={vi.fn()} onReview={vi.fn()} />)
    expect(screen.getByTestId('batch-review-timer')).toHaveTextContent('configured wait: 12s')
    expect(screen.getByTestId('batch-review-timer')).toHaveTextContent('remaining time resumes')
  })

  it('does not show the batch-review timer on other gates', () => {
    render(
      <NeedsDecisionPanel
        session={session({
          escalations: [{
            ...escalation,
            timeoutSource: 'round_wait',
            timeoutSeconds: 45,
            capturedRoundWaitSeconds: 45,
          }],
        })}
        onAnswer={vi.fn()}
        onReview={vi.fn()}
      />,
    )
    expect(screen.queryByTestId('batch-review-timer')).toBeNull()
  })
})

describe('DecisionLogPanel', () => {
  const record: GateDecisionRecord = {
    id: 'decision-1',
    gate: 'direction',
    roundNumber: 1,
    stage: 'exploration',
    actor: 'co_pi',
    mode: 'tiered',
    action: {
      pi_selected: [{ direction: 'A', notes: '' }],
      decision_outcome: 'selected',
    },
    rationale: 'A is tractable',
    claimIds: [],
    escalationId: 'row-1',
    mandateVersion: 2,
    snapshotId: 'snap-1',
    createdAt: '2026-11-12T00:00:00Z',
  }

  beforeEach(() => {
    apiMocks.restoreSnapshot.mockReset()
    apiMocks.getRestoreStatus.mockReset()
  })

  it('restores only records with a snapshot and opens the new session', async () => {
    const onOpenSession = vi.fn()
    apiMocks.restoreSnapshot.mockResolvedValue({ job_id: 'job-1' })
    apiMocks.getRestoreStatus.mockResolvedValue({
      status: 'completed', new_session_id: 'session-restored',
    })
    render(
      <DecisionLogPanel
        sessionId="session-1"
        records={[
          record,
          { ...record, id: 'decision-2', snapshotId: null },
        ]}
        onOpenSession={onOpenSession}
      />,
    )
    fireEvent.click(screen.getByText('Decision log'))
    expect(screen.getAllByText(/A is tractable/).length).toBe(2)
    expect(screen.getAllByText('Co-PI')).toHaveLength(2)
    expect(screen.getAllByRole('button', { name: /Restore before/ })).toHaveLength(1)
    fireEvent.click(screen.getByRole('button', { name: /Restore before/ }))
    await waitFor(() => {
      expect(apiMocks.restoreSnapshot).toHaveBeenCalledWith('session-1', 'snap-1')
      expect(onOpenSession).toHaveBeenCalledWith('session-restored')
    })
  })

  it('renders unified batch-review history when gate records are empty', () => {
    render(
      <DecisionLogPanel
        sessionId="session-1"
        records={[]}
        unifiedHistory={[{
          id: 'review-1',
          reviewAttemptId: 'attempt-1',
          dispatchId: 'dispatch-1',
          roundNumber: 2,
          planId: 'plan-1',
          planVersion: 'plan-1',
          actor: 'co_pi',
          controlAction: 'request_changes',
          continuation: null,
          reasoning: 'The clustering resolution is inconsistent.',
          requestedChanges: 'Repeat clustering.',
          roundStatus: null,
          reviewStatus: 'completed',
          reviewAvailable: true,
          lineageId: 'main',
          createdAt: '2026-11-12T00:00:00Z',
          superseded: false,
        }]}
      />,
    )
    const summary = screen.getByText('Decision log')
    expect(summary.closest('details')).not.toHaveAttribute('open')
    expect(screen.getByText(/clustering resolution/)).not.toBeVisible()
    fireEvent.click(summary)
    expect(summary.closest('details')).toHaveAttribute('open')
    expect(screen.getByText(/Batch reviews/)).toBeInTheDocument()
    expect(screen.getByText(/clustering resolution/)).toBeVisible()
    expect(screen.getByText(/Repeat clustering/)).toBeVisible()
    fireEvent.click(summary)
    expect(screen.getByText(/Repeat clustering/)).not.toBeVisible()
  })

  it('does not expose restore controls without snapshots', () => {
    render(
      <DecisionLogPanel
        sessionId="session-1"
        records={[{ ...record, snapshotId: null }]}
      />,
    )
    fireEvent.click(screen.getByText('Decision log'))
    expect(screen.queryByRole('button', { name: /Restore before/ })).toBeNull()
  })
})

describe('MandateDialog', () => {
  beforeEach(() => {
    apiMocks.apiFetch.mockReset()
    apiMocks.apiFetch.mockResolvedValue({
      success: true,
      data: {
        research_mandate: {
          version: 4,
          objective_id: 'objective',
          objective: 'Updated objective',
          constraints: ['bounded'],
          red_lines: [{ id: 'r1', text: 'no merge' }],
          reserved_decisions: ['direction'],
          autonomy: 'tiered',
          soft_escalation_timeout_seconds: 30,
          updated_at: '2026-11-12T01:00:00Z',
        },
      },
    })
  })

  it('saves the edited mandate and updates the session projection', async () => {
    const onSaved = vi.fn()
    const onClose = vi.fn()
    render(
      <MandateDialog
        session={session({
          researchMandate: {
            version: 3,
            objectiveId: 'objective',
            objective: 'Old objective',
            constraints: [],
            redLines: [],
            reservedDecisions: [],
            autonomy: 'manual',
            softEscalationTimeoutSeconds: -1,
            unattendedHardWaitSeconds: null,
            updatedAt: '2026-11-12T00:00:00Z',
          },
        })}
        onClose={onClose}
        onSaved={onSaved}
      />,
    )
    fireEvent.change(screen.getByDisplayValue('Old objective'), {
      target: { value: 'Updated objective' },
    })
    fireEvent.click(screen.getByRole('button', { name: 'Save' }))
    await waitFor(() => {
      expect(apiMocks.apiFetch).toHaveBeenCalledWith(
        '/session/session-1/mandate',
        expect.objectContaining({ method: 'POST' }),
      )
      expect(onSaved).toHaveBeenCalledWith(
        expect.objectContaining({ version: 4, autonomy: 'tiered' }),
      )
      expect(onClose).toHaveBeenCalled()
    })
  })

  it.each([['', null], ['0', 0], ['45', 45]])('submits the hard wait %j', async (value, expected) => {
    render(<MandateDialog session={session()} onClose={vi.fn()} onSaved={vi.fn()} />)
    const input = screen.getByLabelText('Unattended hard-wait limit')
    fireEvent.change(input, { target: { value: '120' } })
    fireEvent.change(input, { target: { value } })
    fireEvent.click(screen.getByRole('button', { name: 'Save' }))
    await waitFor(() => {
      expect(JSON.parse(apiMocks.apiFetch.mock.calls[0][1].body).unattended_hard_wait_seconds).toBe(expected)
    })
  })

  it.each(['-1', '0.5', '2147483648'])('rejects an invalid hard wait %s', value => {
    render(<MandateDialog session={session()} onClose={vi.fn()} onSaved={vi.fn()} />)
    fireEvent.change(screen.getByLabelText('Unattended hard-wait limit'), { target: { value } })
    expect(screen.getByRole('button', { name: 'Save' })).toBeDisabled()
  })

  it('disables save for an empty objective', () => {
    render(
      <MandateDialog session={session()} onClose={vi.fn()} onSaved={vi.fn()} />,
    )
    fireEvent.change(screen.getByLabelText('Objective'), { target: { value: '   ' } })
    expect(screen.getByRole('button', { name: 'Save' })).toBeDisabled()
  })

  it('saves exact cohort authorization lists', async () => {
    render(
      <MandateDialog session={session()} onClose={vi.fn()} onSaved={vi.fn()} />,
    )
    fireEvent.change(screen.getByLabelText('Allowed excluded samples'), {
      target: { value: 'S1\nS2' },
    })
    fireEvent.change(screen.getByLabelText('Allowed excluded groups'), {
      target: { value: 'G1' },
    })
    fireEvent.change(screen.getByLabelText('Allowed regroupings'), {
      target: { value: 'merge G2 into G1' },
    })
    fireEvent.click(screen.getByRole('button', { name: 'Save' }))
    await waitFor(() => {
      const call = apiMocks.apiFetch.mock.calls.find(
        ([path]) => path === '/session/session-1/mandate',
      )
      if (!call) throw new Error('mandate request was not sent')
      expect(JSON.parse(call[1].body).cohort_authorization).toEqual({
        allowed_excluded_samples: ['S1', 'S2'],
        allowed_excluded_groups: ['G1'],
        allowed_regroupings: ['merge G2 into G1'],
      })
    })
  })
})
