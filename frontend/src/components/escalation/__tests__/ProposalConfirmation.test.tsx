import { fireEvent, render, screen } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'

import type { EscalationRequest, Session, TextAnswerProposal } from '../../../stores/domain'
import { NeedsDecisionPanel } from '../NeedsDecisionPanel'

const escalation: EscalationRequest = {
  id: 'row-1',
  gate: 'round_acceptance',
  gateInstanceId: 'gate-1',
  roundNumber: 2,
  stage: 'round',
  context: 'gate',
  question: {
    text: 'Choose how this batch review should proceed.',
    options: [
      { label: 'Close', action: { control_action: 'close_review', continuation: 'end_analysis' } },
      { label: 'Request a revision', action: { control_action: 'request_changes', requested_change: 'redo' } },
    ],
  },
  category: 'judgement',
  citedRedLines: [],
  status: 'open',
  freeTextFollowupCount: 0,
  mode: 'manual',
  mandateVersion: 2,
  questionRevision: 2,
  createdAt: '2026-11-12T00:00:00Z',
}

function proposal(overrides: Partial<TextAnswerProposal> = {}): TextAnswerProposal {
  return {
    token: 'proposal-token-1',
    text: 'Please check the labels and grant one cycle.',
    action: {
      control_action: 'request_changes',
      requested_change: 'Recheck every sample label against the declaration.',
      extension_cycles: 1,
      remaining_limitations: ['Annotation remains unverified', 'Two samples lack metadata'],
      continuation: 'end_analysis',
    },
    scope: {
      session_id: 'session-1',
      lineage_id: 'main',
      escalation_id: 'row-1',
      gate_instance_id: 'gate-1',
      question_revision: 2,
      presentation_revision: 3,
    },
    ...overrides,
  }
}

function session(pending: TextAnswerProposal): Session {
  return {
    id: 'session-1',
    name: 'Proposal confirmation',
    status: 'waiting_input',
    currentRound: 2,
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
      questionRevision: 2,
      presentationRevision: 3,
    },
    escalations: [{ ...escalation, pendingTextProposal: pending }],
  }
}

function renderProposal(
  pending: TextAnswerProposal,
  language: 'en' | 'zh' = 'en',
) {
  const onTextAnswer = vi.fn().mockResolvedValue(undefined)
  render(
    <NeedsDecisionPanel
      session={session(pending)}
      language={language}
      onAnswer={vi.fn()}
      onTextAnswer={onTextAnswer}
      onReview={vi.fn()}
    />,
  )
  return onTextAnswer
}

describe('interpreted proposal confirmation', () => {
  it('renders the action, body, amount, follow-up and limitations in the session language', () => {
    renderProposal(proposal())

    expect(screen.getByTestId('proposal-action')).toHaveTextContent('Request a revised plan')
    expect(screen.getByTestId('proposal-details')).toHaveTextContent(
      'Recheck every sample label against the declaration.',
    )
    expect(screen.getByTestId('proposal-amount')).toHaveTextContent('1 execution cycle')
    expect(screen.getByTestId('proposal-continuation')).toHaveTextContent('Stop and write the report')
    expect(screen.getByTestId('proposal-limitations')).toHaveTextContent(
      'Annotation remains unverified; Two samples lack metadata',
    )
    expect(screen.getByText('Full data')).toBeInTheDocument()
    expect(screen.getByText(/"control_action": "request_changes"/)).toBeInTheDocument()
  })

  it('renders the same human-readable fields in Chinese', () => {
    renderProposal(proposal(), 'zh')

    expect(screen.getByTestId('proposal-action')).toHaveTextContent('要求修订计划')
    expect(screen.getByTestId('proposal-details')).toHaveTextContent(
      'Recheck every sample label against the declaration.',
    )
    expect(screen.getByTestId('proposal-amount')).toHaveTextContent('1 个执行周期')
    expect(screen.getByTestId('proposal-continuation')).toHaveTextContent('停止并撰写报告')
    expect(screen.getByTestId('proposal-limitations')).toHaveTextContent(
      'Annotation remains unverified; Two samples lack metadata',
    )
    expect(screen.getByText('完整数据')).toBeInTheDocument()
  })

  it('shows the object of a design-consent action', () => {
    renderProposal(proposal({
      action: {
        control_action: 'close_review',
        continuation: 'stage2_planning',
        accept_design: true,
      },
    }))

    expect(screen.getByTestId('proposal-object')).toHaveTextContent(
      'Observed study-design change (this batch only)',
    )
    expect(screen.getByTestId('proposal-continuation')).toHaveTextContent(
      'Continue to stage 2 planning',
    )
  })

  it('shows the raw view only for an unrecognized action', () => {
    renderProposal(proposal({ action: { made_up_action: 'value' } }))

    expect(screen.getByTestId('proposal-raw-action')).toHaveTextContent(
      'Unrecognized action (raw data)',
    )
    expect(screen.getByText(/"made_up_action": "value"/)).toBeInTheDocument()
    expect(screen.queryByTestId('proposal-action')).not.toBeInTheDocument()
    expect(screen.queryByText('Full data')).not.toBeInTheDocument()
  })

  it('discloses that selecting no directions ends the analysis', () => {
    const state = session(proposal({ action: { action: 'select', selections: [] } }))
    state.escalations![0].gate = 'direction'
    state.gateProtocol!.gate = 'direction'
    render(<NeedsDecisionPanel session={state} onAnswer={vi.fn()} onTextAnswer={vi.fn()} onReview={vi.fn()} />)

    expect(screen.getByTestId('proposal-action')).toHaveTextContent('Stop and write the report')
  })

  it('shows the exact limit from a native run-budget question', () => {
    renderProposal(proposal({ action: {
      action: 'extend_run_budget', limit_kind: 'wall_clock', extra_wall_clock_minutes: 30,
    } }), 'zh')
    expect(screen.getByTestId('proposal-action')).toHaveTextContent('追加运行预算')
    expect(screen.getByTestId('proposal-amount')).toHaveTextContent('30 分钟')
  })

  it('hides a proposal from an earlier question revision', () => {
    const old = proposal()
    renderProposal({ ...old, scope: { ...old.scope, question_revision: 1 } })
    expect(screen.queryByTestId('confirm-interpreted-action')).not.toBeInTheDocument()
  })

  it('confirms with the original proposal token and question revision', async () => {
    const onTextAnswer = renderProposal(proposal())
    const confirm = screen.getByTestId('confirm-interpreted-action')

    fireEvent.click(confirm)

    expect(onTextAnswer).toHaveBeenCalledWith(
      'Please check the labels and grant one cycle.', false, 'proposal-token-1',
    )
  })
})
