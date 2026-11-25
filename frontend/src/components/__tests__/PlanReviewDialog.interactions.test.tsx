import { act, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { PlanReviewDialog, type AnalysisPlan } from '../PlanReviewDialog'
import { useAppStore } from '../../stores/appStore'

function plan(status = 'pending', stepStatus = 'pending'): AnalysisPlan {
  return {
    id: 'plan-1',
    phase: 'exploration',
    stage: 'stage1',
    overview: 'Plan overview',
    steps: [{
      id: 1,
      title: 'Quality control',
      method: 'scanpy',
      input: 'adata',
      expected_output: 'QC metrics',
      rationale: 'Establish data quality',
      depends_on: [],
      status: stepStatus,
    }],
    key_decision_points: [],
    expected_runtime: '5 minutes',
    status,
  }
}

const baseProps = {
  open: true,
  dialogueHtml: '<p>dialogue</p>',
  phase: 'exploration',
  round: 1,
  stage: 'stage1',
  onApprove: vi.fn().mockResolvedValue(undefined),
  onSkip: vi.fn().mockResolvedValue(undefined),
  onModify: vi.fn().mockResolvedValue(undefined),
}

afterEach(() => {
  vi.useRealTimers()
  vi.restoreAllMocks()
})

describe('PlanReviewDialog interactions', () => {

  it('lets the user ask for a change without first consenting to the hard plan', async () => {
    useAppStore.setState({ language: 'en' })
    const onModify = vi.fn().mockResolvedValue(undefined)
    const onApprove = vi.fn().mockResolvedValue(undefined)
    render(<PlanReviewDialog {...baseProps} plan={plan()} countdownSeconds={-1}
      hardWait onModify={onModify} onApprove={onApprove} />)
    expect(screen.getByRole('checkbox')).not.toBeChecked()
    expect(screen.getByRole('button', { name: /approve/i })).toBeDisabled()
    fireEvent.click(screen.getByRole('button', { name: /^modify$/i }))
    fireEvent.change(screen.getByRole('textbox'), { target: { value: 'Please retain all samples' } })
    const send = screen.getByRole('button', { name: /submit feedback/i })
    expect(send).toBeEnabled()
    fireEvent.click(send)
    await waitFor(() => expect(onModify).toHaveBeenCalledTimes(1))
    expect(onModify.mock.calls[0][0]).toBe('Please retain all samples')
    expect(onApprove).not.toHaveBeenCalled()
  })

  it('resets the countdown when the plan fingerprint changes', async () => {
    vi.useFakeTimers()
    useAppStore.setState({ language: 'en' })
    const onSkip = vi.fn().mockResolvedValue(undefined)
    const { rerender } = render(
      <PlanReviewDialog
        {...baseProps}
        plan={plan('pending', 'pending')}
        countdownSeconds={2}
        onSkip={onSkip}
      />,
    )

    await act(async () => { vi.advanceTimersByTime(1000) })
    expect(onSkip).not.toHaveBeenCalled()

    rerender(
      <PlanReviewDialog
        {...baseProps}
        plan={plan('revised', 'completed')}
        countdownSeconds={2}
        onSkip={onSkip}
      />,
    )
    expect(screen.getByText('0:02')).toBeInTheDocument()
    await act(async () => { vi.advanceTimersByTime(1000) })
    expect(onSkip).not.toHaveBeenCalled()
  })

  it('renders the text plan body and cohort declaration summary', () => {
    useAppStore.setState({ language: 'en' })
    render(
      <PlanReviewDialog
        {...baseProps}
        plan={{
          ...plan('pending'),
          body: '# Canonical body\n\nRun QC.',
          change_explanation: 'Corrected the cohort.',
          approved_by: 'user',
          cohort_declaration_id: 'cohort-1',
        }}
        cohortDeclaration={{
          id: 'cohort-1',
          planId: 'plan-1',
          planVersion: 'plan-1',
          scope: 'subset',
          excludedSamples: ['s1'],
          excludedGroups: ['g1'],
          regrouping: 'merge A into B',
          subsetRule: null,
          mandateVersion: 3,
          acceptedBy: 'user',
        }}
        countdownSeconds={0}
      />,
    )
    expect(screen.getByText(/Canonical body/)).toBeInTheDocument()
    expect(screen.getByText(/Corrected the cohort/)).toBeInTheDocument()
    expect(screen.getAllByText(/Cohort declaration/).length).toBeGreaterThan(0)
    expect(screen.getByText(/excluded samples: s1/)).toBeInTheDocument()
    expect(screen.getByText(/mandate v3/)).toBeInTheDocument()
  })

  it('auto-skips when a fresh countdown expires', async () => {
    vi.useFakeTimers()
    useAppStore.setState({ language: 'en' })
    const onSkip = vi.fn().mockResolvedValue(undefined)
    render(
      <PlanReviewDialog
        {...baseProps}
        plan={plan()}
        countdownSeconds={1}
        onSkip={onSkip}
      />,
    )

    await act(async () => {
      vi.advanceTimersByTime(1500)
      await Promise.resolve()
    })
    expect(onSkip).toHaveBeenCalledTimes(1)
  })
})
