import { fireEvent, render, screen } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'

import { ResultsView } from '../results/ResultsView'

function renderResults(downloadReport: ReturnType<typeof vi.fn>) {
  return render(<ResultsView controller={{
    currentSession: {
      id: 'results-brief-summary',
      name: 'Results',
      status: 'completed',
      currentRound: 1,
      createdAt: '2026-12-22T00:00:00Z',
      instruction: 'test',
      treatmentGroups: [],
      dataFiles: [],
      biochemistryIndicators: [],
      roundResults: [],
      finalSummary: 'UNIQUE-BRIEF-SUMMARY-SENTINEL',
    },
    curatedCount: 0,
    downloadReport,
    expandedRounds: new Set(),
    graphicAbstract: null,
    integratedReport: null,
    language: 'en',
    orderedFigures: [],
    publicationFigures: [],
    publicationTables: [],
    t: (key: string) => key,
    toggleRound: vi.fn(),
  } as never} />)
}

describe('Results page brief summary removal', () => {
  it('does not render the brief summary card and keeps Download Report available', () => {
    const downloadReport = vi.fn()

    renderResults(downloadReport)

    expect(screen.queryByText('UNIQUE-BRIEF-SUMMARY-SENTINEL')).not.toBeInTheDocument()
    expect(screen.queryByText('finalReport')).not.toBeInTheDocument()

    fireEvent.click(screen.getByRole('button', { name: 'downloadReport' }))

    expect(downloadReport).toHaveBeenCalledTimes(1)
  })
})
