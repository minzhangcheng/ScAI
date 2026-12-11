import { act, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { PlanReviewDialog, type PlanReviewPlan } from '../PlanReviewDialog'
import { useAppStore } from '../../stores/appStore'

function plan(status = 'pending', isRevision = false): PlanReviewPlan {
  return {
    key: 'r01-stage1',
    markdown: '# Quality control\n\n- [x] 1. QC\n- [ ] 2. Cluster',
    stage: 'stage1',
    round_number: 1,
    status,
    is_revision: isRevision,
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

  it('resets the countdown when the plan fingerprint changes', async () => {
    vi.useFakeTimers()
    useAppStore.setState({ language: 'en' })
    const onSkip = vi.fn().mockResolvedValue(undefined)
    const { rerender } = render(
      <PlanReviewDialog
        {...baseProps}
        plan={plan('pending', false)}
        countdownSeconds={2}
        onSkip={onSkip}
      />,
    )

    await act(async () => { vi.advanceTimersByTime(1000) })
    expect(onSkip).not.toHaveBeenCalled()

    rerender(
      <PlanReviewDialog
        {...baseProps}
        plan={plan('revised', true)}
        countdownSeconds={2}
        onSkip={onSkip}
      />,
    )
    expect(screen.getByText('0:02')).toBeInTheDocument()
    await act(async () => { vi.advanceTimersByTime(1000) })
    expect(onSkip).not.toHaveBeenCalled()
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

  it('renders the plan markdown and the revision notice', () => {
    useAppStore.setState({ language: 'en' })
    render(
      <PlanReviewDialog
        {...baseProps}
        plan={plan('pending', true)}
        countdownSeconds={0}
      />,
    )

    expect(screen.getByRole('heading', { name: 'Quality control' })).toBeInTheDocument()
    expect(screen.getAllByRole('checkbox')).toHaveLength(2)
    expect(screen.getByText('This plan was revised based on your feedback.')).toBeInTheDocument()
  })

  it('invokes onApprove', async () => {
    useAppStore.setState({ language: 'en' })
    const onApprove = vi.fn().mockResolvedValue(undefined)
    render(
      <PlanReviewDialog
        {...baseProps}
        plan={plan()}
        countdownSeconds={0}
        onApprove={onApprove}
      />,
    )

    fireEvent.click(screen.getByRole('button', { name: 'Approve Plan' }))

    await waitFor(() => expect(onApprove).toHaveBeenCalledTimes(1))
  })

  it('invokes onSkip', async () => {
    useAppStore.setState({ language: 'en' })
    const onSkip = vi.fn().mockResolvedValue(undefined)
    render(
      <PlanReviewDialog
        {...baseProps}
        plan={plan()}
        countdownSeconds={0}
        onSkip={onSkip}
      />,
    )

    fireEvent.click(screen.getByRole('button', { name: 'Skip (let PI decide)' }))

    await waitFor(() => expect(onSkip).toHaveBeenCalledTimes(1))
  })

  it('invokes onModify with the submitted feedback', async () => {
    useAppStore.setState({ language: 'en' })
    const onModify = vi.fn().mockResolvedValue(undefined)
    render(
      <PlanReviewDialog
        {...baseProps}
        plan={plan()}
        countdownSeconds={0}
        onModify={onModify}
      />,
    )

    fireEvent.click(screen.getByRole('button', { name: 'Modify' }))
    fireEvent.change(screen.getByRole('textbox'), {
      target: { value: 'Add batch correction' },
    })
    fireEvent.click(screen.getByRole('button', { name: 'Submit Feedback' }))

    await waitFor(() => expect(onModify).toHaveBeenCalledWith('Add batch correction'))
  })
})
