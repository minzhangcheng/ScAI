import { cleanup, render, screen } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'

import { ReportView } from '../report/ReportView'
import { ResultsView } from '../results/ResultsView'

vi.mock('../report/ReportStatus', () => ({
  ReportStatus: () => null,
}))

const translate = (key: string) => key

const currentSession = {
  id: 'layout-session',
  name: 'Layout session',
  status: 'completed',
  currentRound: 2,
  analysisPhase: 'innovation',
  createdAt: '2026-12-21T00:00:00Z',
  instruction: 'test',
  treatmentGroups: [],
  dataFiles: [],
  biochemistryIndicators: [],
  roundResults: [],
  finalSummary: 'Final summary',
}

describe('Task 11 header wrapping', () => {
  it('wraps the Results and Report title rows and toolbars', () => {
    render(<ResultsView controller={{
      currentSession,
      curatedCount: 0,
      downloadReport: vi.fn(),
      expandedRounds: new Set(),
      graphicAbstract: null,
      integratedReport: null,
      language: 'en',
      loading: false,
      orderedFigures: [],
      publicationFigures: [],
      publicationTables: [],
      t: translate,
      toggleRound: vi.fn(),
    } as never} />)

    const resultsHeader = screen.getByText('analysisResults').parentElement?.parentElement
    expect(resultsHeader).toHaveClass('flex-wrap')
    expect(screen.getByRole('link', { name: /View Full Report/ }).parentElement).toHaveClass('flex-wrap')
    cleanup()

    render(<ReportView controller={{
      archiveWarning: null,
      currentSession,
      doGenerateReport: vi.fn(),
      downloadError: null,
      downloadReportArtifact: vi.fn(),
      generateReport: vi.fn(),
      generating: false,
      language: 'en',
      legacyReadOnly: false,
      openHtmlInNewTab: vi.fn(),
      preview: { has_html: false, report: '' },
      report: { status: 'completed', current_step: '', progress: 100 },
      reportArchives: [],
      safeDownload: vi.fn(),
      setDownloadError: vi.fn(),
      setShowValidationDialog: vi.fn(),
      showConfigPanel: vi.fn(),
      showValidationDialog: false,
      t: translate,
      validating: false,
      validationMessage: '',
      validationUncertain: false,
    } as never} />)

    const reportHeader = screen.getByText('Detailed Research Report').parentElement?.parentElement
    expect(reportHeader).toHaveClass('flex-wrap')
    expect(screen.getByTestId('report-generate').parentElement).toHaveClass('flex-wrap')
  })
})
