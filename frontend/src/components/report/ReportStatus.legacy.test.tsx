import { render, screen } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'

import { ReportStatus } from './ReportStatus'

const legacyController = {
  report: null,
  preview: null,
  loading: false,
  generating: false,
  error: null,
  language: 'en',
  generateReport: vi.fn(),
  legacyReadOnly: true,
  currentSession: { id: 's', legacyReadOnly: true },
}

describe('legacy read-only report generation', () => {
  it('disables report generation for a legacy session without a report', () => {
    render(<ReportStatus controller={legacyController as never} />)

    const buttons = screen.getAllByTestId('report-generate')
    expect(buttons.length).toBeGreaterThan(0)
    for (const button of buttons) {
      expect(button).toBeDisabled()
    }
  })

  it('disables regeneration for a legacy session with a report', () => {
    render(<ReportStatus controller={{
      ...legacyController,
      report: {
        id: 'r', session_id: 's', title: 'T', abstract: '', sections: [],
        conclusions: '', figures: [], tables: [], generated_at: '', status: 'completed',
        progress: 100, current_step: 'done',
      },
    } as never} />)

    const buttons = screen.getAllByTestId('report-generate')
    expect(buttons.length).toBeGreaterThan(0)
    for (const button of buttons) {
      expect(button).toBeDisabled()
    }
  })
})
