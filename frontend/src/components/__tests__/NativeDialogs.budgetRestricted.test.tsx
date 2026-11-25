import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'

import { AnnotationConfirmationDialog } from '../AnnotationConfirmationDialog'
import { ExplorationReportDialog, type ExplorationReport } from '../ExplorationReportDialog'
import { RoundFeedbackDialog } from '../RoundFeedbackDialog'
import type { RoundSummary } from '../../types'

const report: ExplorationReport = {
  cluster_overview: '',
  data_quality_warnings: [],
  strongest_heterogeneity: [],
  key_pathway_changes: [],
  abnormal_markers: [],
  low_confidence_annotations: [],
  pi_direction_assessment: '',
  research_direction_candidates: [{
    direction: 'Candidate direction',
    rationale: 'Candidate rationale',
  }],
}

const annotations = [{
  cluster_id: '7',
  cell_type: 'Hepatocyte',
  confidence: 'high',
  key_markers: ['Alb'],
  subtypes: [],
  evidence: '',
  n_cells: 100,
  alternative_cell_types: [],
  low_confidence_reason: '',
  user_confirmed: false,
  user_override: null,
}]

const roundSummary = {
  round: 2,
  summary: 'Round summary text',
  findings: ['finding one'],
  dataRequests: { pathology: [], biochemistry: [], other: [] },
  status: 'waiting_input' as const,
  phase: 'innovation' as const,
  integrationCandidates: [],
} as unknown as RoundSummary

describe('native gates restricted by the exhausted wall-clock', () => {
  it('offers no delegated decision or timer on the direction gate', async () => {
    const onChooseDirections = vi.fn().mockResolvedValue(undefined)
    const onLetPiDecide = vi.fn().mockResolvedValue(undefined)
    const onStopSummarize = vi.fn()
    const props = {
      report,
      roundSummary: 'Round complete',
      language: 'en' as const,
      countdownSeconds: 30,
      onChooseDirections,
      onLetPiDecide,
      onRequestSupplementary: vi.fn().mockResolvedValue(undefined),
      onClose: vi.fn(),
    }
    const { rerender } = render(
      <ExplorationReportDialog {...props} onStopSummarize={onStopSummarize} />,
    )

    fireEvent.click(screen.getByRole('button', { name: 'Request More Analysis' }))
    expect(screen.getByPlaceholderText(/search for more literature/i)).toBeInTheDocument()

    rerender(<ExplorationReportDialog {...props} supplementBlocked onStopSummarize={onStopSummarize} />)
    expect(screen.getByRole('button', { name: /let co-pi decide/i })).toBeEnabled()
    expect(screen.getByRole('button', { name: 'Request More Analysis' })).toBeDisabled()
    expect(screen.queryByRole('button', { name: 'Submit' })).toBeNull()

    rerender(
      <ExplorationReportDialog {...props} budgetBlocked onStopSummarize={onStopSummarize} />,
    )

    expect(screen.queryByRole('button', { name: /let co-pi decide/i })).toBeNull()
    expect(screen.getByRole('button', { name: 'Request More Analysis' })).toBeDisabled()
    expect(screen.queryByRole('button', { name: 'Submit' })).toBeNull()
    expect(screen.queryByText('0:30')).toBeNull()
    expect(onLetPiDecide).not.toHaveBeenCalled()

    fireEvent.click(screen.getByText('Candidate direction'))
    fireEvent.click(screen.getByRole('button', { name: 'Start Innovation Analysis' }))
    await waitFor(() => expect(onChooseDirections).toHaveBeenCalledTimes(1))

    fireEvent.click(screen.getByRole('button', { name: 'Stop & Summarize' }))
    expect(onStopSummarize).toHaveBeenCalledTimes(1)
  })

  it('keeps annotation confirmation and Stop but drops the server timer', async () => {
    const onConfirm = vi.fn().mockResolvedValue(undefined)
    const onStopSummarize = vi.fn()
    render(
      <AnnotationConfirmationDialog
        annotations={annotations}
        tissue="liver"
        organism="mouse"
        tissueSummary=""
        language="en"
        countdownSeconds={5}
        onConfirm={onConfirm}
        onRequestSupplementary={vi.fn().mockResolvedValue(undefined)}
        onStopSummarize={onStopSummarize}
        onClose={vi.fn()}
        budgetBlocked
      />,
    )

    expect(screen.queryByText(/server decides in/i)).toBeNull()
    expect(screen.getByRole('button', { name: 'Request More Analysis' })).toBeDisabled()
    expect(screen.getByRole('button', { name: 'Confirm All Annotations' })).toBeEnabled()

    fireEvent.click(screen.getByRole('button', { name: 'Confirm All Annotations' }))
    await waitFor(() => expect(onConfirm).toHaveBeenCalledWith(
      [expect.objectContaining({ cluster_id: '7', user_confirmed: true })],
      false,
    ))

    fireEvent.click(screen.getByRole('button', { name: 'Stop & Summarize' }))
    expect(onStopSummarize).toHaveBeenCalledTimes(1)
  })

  it('keeps round continue, send and Stop while the countdown is suppressed', async () => {
    const onSend = vi.fn().mockResolvedValue(undefined)
    const onSkip = vi.fn().mockResolvedValue(undefined)
    const onStopSummarize = vi.fn()
    render(
      <RoundFeedbackDialog
        roundNumber={2}
        maxRounds={5}
        roundSummary={roundSummary}
        language="en"
        countdownSeconds={30}
        treatmentGroups={[]}
        onSend={onSend}
        onSkip={onSkip}
        onRequestSupplementary={vi.fn().mockResolvedValue(undefined)}
        onStopSummarize={onStopSummarize}
        budgetBlocked
      />,
    )

    expect(screen.queryByText('0:30')).toBeNull()
    expect(screen.getByRole('button', { name: 'Request More Analysis' })).toBeDisabled()
    expect(screen.getByRole('button', { name: /Continue/ })).toBeEnabled()
    expect(screen.getByTitle('Send')).toBeDisabled()

    fireEvent.click(screen.getByRole('button', { name: /Continue/ }))
    await waitFor(() => expect(onSkip).toHaveBeenCalledWith(false))

    fireEvent.change(screen.getByRole('textbox'), {
      target: { value: 'decide with the current evidence' },
    })
    expect(screen.getByTitle('Send')).toBeEnabled()
    fireEvent.click(screen.getByTitle('Send'))
    await waitFor(() => expect(onSend).toHaveBeenCalledTimes(1))

    fireEvent.click(screen.getByRole('button', { name: 'Summarize' }))
    expect(onStopSummarize).toHaveBeenCalledTimes(1)
  })
})
