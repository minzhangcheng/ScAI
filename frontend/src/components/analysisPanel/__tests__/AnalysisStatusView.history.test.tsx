import { act, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import { apiFetch } from '../../../hooks/api/client'
import { AnalysisStatusView } from '../AnalysisStatusView'
import type { AnalysisPanelController } from '../useAnalysisPanelController'

vi.mock('../../../hooks/api/client', () => ({
  apiFetch: vi.fn(),
}))

const mockedApiFetch = vi.mocked(apiFetch)

function controller(overrides: Record<string, unknown> = {}): AnalysisPanelController {
  return {
    agents: [],
    currentSession: {
      id: 'session-a',
      status: 'completed',
      currentRound: 5,
      restoreBranchId: 'main',
      planVersions: [{
        id: 'plan-1',
        stage: 'stage1',
        status: 'approved',
        approvedBy: 'user',
        changeExplanation: 'first',
      }],
      batchSummaries: [],
      roundLoopPublic: {},
      ...overrides,
    },
    expandedRound: null,
    getAgentStatus: () => 'done',
    language: 'en',
    roundSummaries: [],
    setExpandedRound: vi.fn(),
    t: (key: string) => key,
    unresolvedErrors: [],
  } as unknown as AnalysisPanelController
}

describe('AnalysisStatusView historical batch/plan owners', () => {
  beforeEach(() => {
    mockedApiFetch.mockReset()
  })

  it('ignores a plan response after switching branches of the same session', async () => {
    let resolveOld!: (value: unknown) => void
    mockedApiFetch.mockReturnValueOnce(new Promise(resolve => {
      resolveOld = resolve
    }) as never)
    const { rerender } = render(<AnalysisStatusView controller={controller()} />)
    fireEvent.click(screen.getByRole('button', { name: 'View' }))
    rerender(<AnalysisStatusView controller={controller({ restoreBranchId: 'child' })} />)
    await act(async () => {
      resolveOld({ id: 'plan-1', body: 'STALE PLAN', stage: 'stage1', status: 'approved' })
    })
    expect(screen.queryByText('STALE PLAN')).not.toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'View' })).toBeEnabled()
  })

  it('uses the plan-version button to view and collapse a historical plan', async () => {
    mockedApiFetch.mockResolvedValueOnce({
      id: 'plan-1',
      body: '# Historical plan\n\nRun QC.',
      stage: 'stage1',
      status: 'approved',
    })
    render(<AnalysisStatusView controller={controller()} />)

    fireEvent.click(screen.getByRole('button', { name: 'View' }))

    await screen.findByText('Run QC.')
    expect(mockedApiFetch).toHaveBeenCalledWith('/session/session-a/plans/plan-1')

    const collapse = screen.getByRole('button', { name: 'Collapse' })
    expect(collapse).toHaveAttribute('aria-expanded', 'true')
    fireEvent.click(collapse)
    expect(screen.queryByText('Run QC.')).not.toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'View' })).toHaveAttribute('aria-expanded', 'false')
    expect(mockedApiFetch).toHaveBeenCalledTimes(1)
  })

  it('loads an arbitrary historical round and renders its full declaration', async () => {
    mockedApiFetch.mockResolvedValueOnce({
      batches: [{
        dispatch_id: 'dispatch-old',
        round_number: 3,
        budget_scope: 'r3:full',
        stage: 'full',
        plan_id: 'plan-old',
        plan_version: 'plan-old',
        kind: 'initial',
        origin: 'co_pi',
        state: 'completed',
        result_status: 'completed',
        review_status: 'reviewed',
        review_action: 'close_review',
        review_reasoning: 'closed',
        additional_execution_cycles_used: 0,
        additional_execution_cycles_limit: 3,
        lineage_id: 'main',
        declaration: {
          id: 'decl-old',
          scope: 'subset',
          excluded_samples: ['S3'],
          excluded_groups: ['G2'],
          regrouping: 'merge G2 into G1',
        },
      }],
    })
    render(<AnalysisStatusView controller={controller()} />)

    fireEvent.change(screen.getByLabelText('batchHistoryRound'), {
      target: { value: '3' },
    })
    fireEvent.click(screen.getByRole('button', { name: 'batchLoadHistory' }))

    await screen.findByText(/excluded samples: S3/)
    expect(mockedApiFetch).toHaveBeenCalledWith(
      '/session/session-a/batches?round=3',
    )
    expect(screen.getByText(/excluded groups: G2/)).toBeInTheDocument()
    expect(screen.getByText(/merge G2 into G1/)).toBeInTheDocument()
  })

  it('ignores a delayed response from the previous session', async () => {
    let resolveOld: (value: unknown) => void = () => {}
    mockedApiFetch.mockReturnValueOnce(new Promise((resolve) => {
      resolveOld = resolve
    }) as never)
    const first = controller()
    const { rerender } = render(<AnalysisStatusView controller={first} />)
    fireEvent.click(screen.getByRole('button', { name: 'batchLoadHistory' }))

    rerender(<AnalysisStatusView controller={controller({
      id: 'session-b', currentRound: 1,
    })} />)
    resolveOld({
      batches: [{
        dispatch_id: 'stale-dispatch',
        round_number: 4,
        state: 'completed',
        review_status: 'reviewed',
        review_reasoning: 'stale reasoning',
      }],
    })

    await waitFor(() => {
      expect(screen.queryByText('stale reasoning')).not.toBeInTheDocument()
    })
  })
})
