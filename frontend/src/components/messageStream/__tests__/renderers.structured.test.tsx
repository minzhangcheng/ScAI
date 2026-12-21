import { render, screen } from '@testing-library/react'
import { describe, expect, it } from 'vitest'

import { renderMessageContent, summarizeStructured } from '../renderers'
import type { MessageRenderContext } from '../types'

const t = ((key: string) => key) as MessageRenderContext['t']

function context(type: string, content: Record<string, unknown>): MessageRenderContext {
  return {
    message: {
      id: `message-${type}`,
      type,
      content,
      timestamp: '2026-08-10T00:00:00Z',
    } as MessageRenderContext['message'],
    language: 'en',
    expanded: true,
    setExpanded: () => {},
    isDark: false,
    bgColor: '',
    t,
  }
}

describe('structured message summaries', () => {
  it.each([
    [
      'plan_review',
      {
        plan: {
          key: 'r01-plan',
          markdown: '# Round 1 plan\n\n- [ ] Inspect the data',
          stage: 'stage1',
          round_number: 1,
          status: 'draft',
          is_revision: false,
        },
        phase: 'planning',
        round: 1,
        stage: 'full',
        wait_seconds: 120,
      },
      'Plan review',
    ],
    ['plan_approved', { plan_key: 'r01-plan', action: 'approve' }, 'Plan approved'],
    [
      'round_summary',
      {
        round: 2,
        max_rounds: 5,
        summary: 'The treatment group shows a coherent response.',
        status: 'waiting_input',
        wait_policy: 'countdown',
        phase: 'innovation',
      },
      'Round 2',
    ],
    [
      'integration_complete',
      {
        cycle: 1,
        reason: 'No sufficiently novel research direction was found.',
        html_url: '/api/session/session-1/integration-report/html',
      },
      'Integration complete',
    ],
    [
      'detailed_report',
      {
        status: 'completed',
        current_step: 'Complete',
        title: 'Detailed Research Report',
        sections_count: 3,
        figures_count: 2,
        tables_count: 1,
        partial_reasons: [],
      },
      'Detailed report',
    ],
  ])('renders %s as a summary and collapsed details without raw JSON', (type, content, expected) => {
    const { container } = render(
      <>{renderMessageContent(context(type, content as Record<string, unknown>))}</>,
    )

    expect(container.textContent).toContain(expected)
    expect(container.textContent).not.toContain('{"')
    expect(container.querySelector('details')?.open).toBe(false)
    expect(screen.getByText('Details')).toBeInTheDocument()
  })

  it('builds a readable one-line summary for known structured events', () => {
    expect(summarizeStructured('round_summary', { round: 4, summary: 'Clear result' }))
      .toContain('Round 4')
    expect(summarizeStructured('detailed_report', { title: 'Report title', status: 'completed' }))
      .toContain('Report title')
    expect(summarizeStructured('integration_complete', { cycle: 2, reason: 'Complete' }))
      .not.toContain('{"')
  })
})
