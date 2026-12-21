import { render, screen } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'

import { ExplorationReportDialog, type ExplorationReport } from '../ExplorationReportDialog'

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
    functional_impact: 'high',
    artifact_risk: 'high',
  }],
}

describe('Exploration report artifact risk', () => {
  it('uses a warning color for high artifact risk while keeping high impact positive', () => {
    render(
      <ExplorationReportDialog
        report={report}
        roundSummary="Round complete"
        language="en"
        countdownSeconds={-1}
        onChooseDirections={vi.fn().mockResolvedValue(undefined)}
        onLetPiDecide={vi.fn().mockResolvedValue(undefined)}
        onRequestSupplementary={vi.fn().mockResolvedValue(undefined)}
        onClose={vi.fn()}
      />,
    )

    const impactBadge = screen.getByText('Impact:').nextElementSibling
    const riskBadge = screen.getByText('Artifact risk:').nextElementSibling

    expect(impactBadge).toHaveClass('bg-emerald-100')
    expect(riskBadge).toHaveTextContent('High')
    expect(riskBadge).toHaveClass('bg-red-100')
    expect(riskBadge).not.toHaveClass('bg-emerald-100')
  })
})
