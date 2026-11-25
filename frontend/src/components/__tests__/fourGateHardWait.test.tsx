import { act, fireEvent, render, renderHook, screen } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'

import { IntegrationGatePanel } from '../IntegrationGatePanel'
import { useAnnotationDialogController } from '../annotation/useAnnotationDialogController'
import { useRoundFeedbackController } from '../roundFeedback/useRoundFeedbackController'
import type { EscalationRequest } from '../../stores/domain'
import type { RoundSummary } from '../../types'

function hardEscalation(overrides: Partial<EscalationRequest> = {}): EscalationRequest {
  return {
    id: 'hard-row',
    gate: 'round_acceptance',
    gateInstanceId: 'gate-1',
    roundNumber: 2,
    stage: 'round',
    question: {
      text: 'Hard decision?',
      options: [{ label: 'Continue', action: { action: 'continue' } }],
    },
    category: 'hard',
    citedRedLines: [],
    status: 'open',
    freeTextFollowupCount: 0,
    mode: 'legacy',
    mandateVersion: 1,
    questionRevision: 3,
    createdAt: '2026-11-12T00:00:00Z',
    ...overrides,
  }
}

describe('hard gate rows require explicit confirmation', () => {
  it('does not confirm annotations before the hard-wait checkbox is checked', async () => {
    const onConfirm = vi.fn().mockResolvedValue(undefined)
    const { result } = renderHook(() => useAnnotationDialogController({
      annotations: [],
      tissue: 'liver',
      organism: 'human',
      tissueSummary: '',
      language: 'en',
      countdownSeconds: -1,
      onConfirm,
      onRequestSupplementary: vi.fn().mockResolvedValue(undefined),
      onClose: vi.fn(),
      escalation: hardEscalation({ gate: 'annotation' }),
    }))
    expect(result.current.hardWaitRequired).toBe(true)
    await act(async () => { await result.current.handleConfirmAll() })
    expect(onConfirm).not.toHaveBeenCalled()
    act(() => { result.current.setHardWaitConfirmed(true) })
    await act(async () => { await result.current.handleConfirmAll() })
    expect(onConfirm).toHaveBeenCalledWith([], true)
  })

  it('does not continue a hard round before confirmation and forwards it afterwards', async () => {
    const onSkip = vi.fn().mockResolvedValue(undefined)
    const { result } = renderHook(() => useRoundFeedbackController({
      roundNumber: 2,
      maxRounds: 3,
      roundSummary: {} as RoundSummary,
      language: 'en',
      countdownSeconds: -1,
      treatmentGroups: [],
      onSend: vi.fn().mockResolvedValue(undefined),
      onSkip,
      onRequestSupplementary: vi.fn().mockResolvedValue(undefined),
      escalation: hardEscalation(),
    }))
    await act(async () => { await result.current.handleSkip() })
    expect(onSkip).not.toHaveBeenCalled()
    act(() => { result.current.setHardWaitConfirmed(true) })
    await act(async () => { await result.current.handleSkip() })
    expect(onSkip).toHaveBeenCalledWith(true)
  })

  it('does not send round feedback before confirmation and forwards it afterwards', async () => {
    const onSend = vi.fn().mockResolvedValue(undefined)
    const { result } = renderHook(() => useRoundFeedbackController({
      roundNumber: 2,
      maxRounds: 3,
      roundSummary: {} as RoundSummary,
      language: 'en',
      countdownSeconds: -1,
      treatmentGroups: [],
      onSend,
      onSkip: vi.fn().mockResolvedValue(undefined),
      onRequestSupplementary: vi.fn().mockResolvedValue(undefined),
      escalation: hardEscalation(),
    }))
    act(() => {
      result.current.handleInputChange({ target: { value: 'please focus on QC' } } as never)
    })
    await act(async () => { await result.current.handleSend() })
    expect(onSend).not.toHaveBeenCalled()
    act(() => { result.current.setHardWaitConfirmed(true) })
    await act(async () => { await result.current.handleSend() })
    expect(onSend).toHaveBeenCalledWith('please focus on QC', [], true)
  })

  it('blocks integration actions until the checkbox is checked', async () => {
    const onLetPiDecide = vi.fn().mockResolvedValue(undefined)
    render(<IntegrationGatePanel
      cycle={1}
      candidates={[{ direction: 'Direction A', direction_id: 'a' }]}
      onSubmit={vi.fn().mockResolvedValue(undefined)}
      onFinalize={vi.fn().mockResolvedValue(undefined)}
      onLetPiDecide={onLetPiDecide}
      countdownSeconds={-1}
      language="en"
      onClose={vi.fn()}
      escalation={hardEscalation({ gate: 'integration' })}
    />)
    const decide = screen.getByRole('button', { name: /let co-pi decide/i })
    fireEvent.click(decide)
    expect(onLetPiDecide).not.toHaveBeenCalled()
    const checkboxes = screen.getAllByRole('checkbox')
    fireEvent.click(checkboxes[checkboxes.length - 1])
    fireEvent.click(decide)
    await act(async () => { await Promise.resolve() })
    expect(onLetPiDecide).toHaveBeenCalledWith(true)
  })
})
