import { act, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { PlanReviewDialog, type AnalysisPlan } from '../PlanReviewDialog'
import { useAppStore } from '../../stores/appStore'
import type { CohortDeclarationSummary } from '../../stores/domain'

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

  it('submits an exact checklist edit under the displayed plan without approving it', async () => {
    useAppStore.setState({ language: 'en' })
    const onModify = vi.fn().mockResolvedValue(undefined)
    const entry = { id: 'fig-1', kind: 'figure' as const, text: 'Volcano plot' }
    const current = { ...plan(), deliverables: [entry] }
    render(<PlanReviewDialog {...baseProps} plan={current} countdownSeconds={-1} hardWait onModify={onModify} />)
    expect(screen.getByText(/Volcano plot/)).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: /^modify$/i }))
    fireEvent.change(screen.getByRole('textbox', { name: 'Deliverable description' }),
      { target: { value: 'MA plot' } })
    fireEvent.click(screen.getByRole('button', { name: /submit feedback/i }))
    await waitFor(() => expect(onModify).toHaveBeenCalledOnce())
    expect(JSON.parse(onModify.mock.calls[0][0])).toEqual({
      type: 'edit_plan_deliverables', plan_id: current.id, feedback: '',
      deliverables: [{ ...entry, text: 'MA plot' }],
    })
    expect(baseProps.onApprove).not.toHaveBeenCalled()
  })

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

  const cohortSummary: CohortDeclarationSummary = {
    id: 'cohort-1',
    planId: 'plan-1',
    planVersion: 'plan-1',
    scope: 'subset',
    excludedSamples: ['s1'],
    excludedGroups: [],
    regrouping: null,
    subsetRule: null,
    mandateVersion: 3,
    acceptedBy: 'user',
  }

  const labelsCopy = {
    en: {
      verified: 'Sample labels verified against the applicable verified label set',
      unverified: 'Sample labels not verified: no verified label map for this data source',
      unknown: 'Sample label verification unknown: the applicable label set is ambiguous or was not recorded',
      sourceChanged: 'The data source or sample map changed after the plan was drafted.',
    },
    zh: {
      verified: '样本标签已按适用的已验证标签集合核验',
      unverified: '样本标签未核验：该数据来源没有已验证的标签映射',
      unknown: '样本标签核验状态未知：适用的标签集合存在歧义或未被记录',
      sourceChanged: '计划起草后，数据来源或样本映射发生了变化。',
    },
  } as const

  describe.each(['en', 'zh'] as const)('cohort label verification (%s)', (language) => {
    const copy = labelsCopy[language]
    const dialog = (declaration: Partial<CohortDeclarationSummary>) => (
      <PlanReviewDialog
        {...baseProps}
        plan={{ ...plan(), body: '# Canonical body' }}
        cohortDeclaration={{ ...cohortSummary, ...declaration }}
        countdownSeconds={0}
      />
    )

    it('renders every tri-state without inferring a conclusion', () => {
      useAppStore.setState({ language })
      const { rerender } = render(dialog({ labelsVerified: true }))
      expect(screen.getByText(copy.verified)).toBeInTheDocument()
      expect(screen.queryByText(copy.sourceChanged)).not.toBeInTheDocument()

      rerender(dialog({ labelsVerified: false }))
      expect(screen.getByText(copy.unverified)).toBeInTheDocument()
      expect(screen.queryByText(copy.verified)).not.toBeInTheDocument()

      rerender(dialog({ labelsVerified: null }))
      expect(screen.getByText(copy.unknown)).toBeInTheDocument()
      expect(screen.queryByText(copy.unverified)).not.toBeInTheDocument()

      rerender(dialog({ labelsVerified: undefined }))
      expect(screen.getByText(copy.unknown)).toBeInTheDocument()
    })

    it('shows the source-changed notice only for an explicit true', () => {
      useAppStore.setState({ language })
      const { rerender } = render(
        dialog({ labelsVerified: true, labelsSourceChanged: true }),
      )
      expect(screen.getByText(copy.sourceChanged)).toBeInTheDocument()

      rerender(dialog({ labelsVerified: true, labelsSourceChanged: false }))
      expect(screen.queryByText(copy.sourceChanged)).not.toBeInTheDocument()

      rerender(dialog({ labelsVerified: true, labelsSourceChanged: null }))
      expect(screen.queryByText(copy.sourceChanged)).not.toBeInTheDocument()
    })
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
