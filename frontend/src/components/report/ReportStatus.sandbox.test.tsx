import { render, screen } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'

import { ReportStatus } from './ReportStatus'

describe('report HTML preview', () => {
  it('renders fetched report HTML only inside a script-free sandbox', () => {
    render(<ReportStatus controller={{
      error: null,
      generateReport: vi.fn(),
      generating: false,
      language: 'en',
      loading: false,
      report: {
        id: 'r', session_id: 's', title: 'T', abstract: '', sections: [],
        conclusions: '', figures: [], tables: [], generated_at: '', status: 'completed',
        progress: 100, current_step: 'done',
      },
      preview: {
        session_id: 's',
        html_url: '/api/session/s/report/html',
        download_url: '/api/session/s/report/download-full',
        report: null,
        html_content: '<html><head></head><body><script></script><p>Report</p></body></html>',
        figures: [],
        tables: [],
        has_html: true,
      },
    } as never} />)

    const frame = screen.getByTitle('Report')
    expect(frame).toHaveAttribute('sandbox', '')
    const srcDoc = frame.getAttribute('srcdoc') || ''
    expect(srcDoc).not.toContain('<script')
    expect(srcDoc).toContain("script-src 'none'")
    expect(srcDoc).toContain('<p>Report</p>')
  })
})
