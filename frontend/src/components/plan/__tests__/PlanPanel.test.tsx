import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import { PlanPanel } from '../PlanPanel'
import type { PlanDocView, Session } from '../../../stores/appStore'
import { useAppStore } from '../../../stores/appStore'
import { fetchAndDownload } from '../../../utils/download'

vi.mock('../../../utils/download', () => ({ fetchAndDownload: vi.fn() }))

function planDoc(overrides: Partial<PlanDocView> = {}): PlanDocView {
  return {
    key: 'r01-stage1',
    round_number: 1,
    stage: 'stage1',
    direction: '',
    status: 'approved',
    markdown: '# Analysis plan\n\n- [x] 1. QC\n- [ ] 2. Cluster',
    done: 1,
    total: 2,
    revision_count: 0,
    created_at: '2026-12-11T09:00:00',
    approved_at: '2026-12-11T09:05:00',
    finished_at: null,
    ...overrides,
  }
}

function session(overrides: Partial<Session> = {}): Session {
  return {
    id: 'session-a',
    name: 'session-a',
    status: 'running',
    currentRound: 1,
    createdAt: '2026-12-11T09:00:00',
    instruction: 'test',
    treatmentGroups: [],
    dataFiles: [],
    biochemistryIndicators: [],
    roundResults: [],
    ...overrides,
  }
}

describe('PlanPanel', () => {
  beforeEach(() => {
    useAppStore.setState({ language: 'en' })
    vi.mocked(fetchAndDownload).mockReset().mockResolvedValue(undefined)
  })

  it('renders the active plan markdown with checkbox progress', () => {
    const plan = planDoc()
    render(<PlanPanel session={session({ planDocs: [plan], activePlanKey: plan.key })} />)

    expect(screen.getByText('Analysis Plan')).toBeInTheDocument()
    expect(screen.getByText(/1\/2/)).toBeInTheDocument()
    expect(screen.getByRole('heading', { name: 'Analysis plan' })).toBeInTheDocument()

    const checkboxes = screen.getAllByRole('checkbox')
    expect(checkboxes).toHaveLength(2)
    expect(checkboxes[0]).toBeChecked()
    expect(checkboxes[1]).not.toBeChecked()
  })

  it('shows the plan status label', () => {
    const plan = planDoc({ status: 'executing' })
    render(<PlanPanel session={session({ planDocs: [plan], activePlanKey: plan.key })} />)

    expect(screen.getByText('Executing')).toBeInTheDocument()
    expect(screen.getByTestId('plan-status')).toHaveTextContent('Executing')
  })

  it('falls back to the raw status for unknown values', () => {
    const plan = planDoc({ status: 'paused' })
    render(<PlanPanel session={session({ planDocs: [plan], activePlanKey: plan.key })} />)

    expect(screen.getByText('paused')).toBeInTheDocument()
    expect(screen.getByTestId('plan-status')).toHaveTextContent('paused')
  })

  it('renders nothing when the session has no plan', () => {
    const { container } = render(<PlanPanel session={session()} />)

    expect(container).toBeEmptyDOMElement()
  })

  it('collapses the plan body while keeping the title row', () => {
    const plan = planDoc()
    render(<PlanPanel session={session({ planDocs: [plan], activePlanKey: plan.key })} />)

    fireEvent.click(screen.getByRole('button', { name: /Analysis Plan/ }))

    expect(screen.getByText('Analysis Plan')).toBeInTheDocument()
    expect(screen.queryByRole('heading', { name: 'Analysis plan' })).not.toBeInTheDocument()
  })

  it('downloads the active plan and all plans for the branch', async () => {
    const plan = planDoc()
    render(<PlanPanel session={session({
      planDocs: [plan], activePlanKey: plan.key, restoreBranchId: 'b-1',
    })} />)

    fireEvent.click(screen.getByTestId('plan-download'))
    await waitFor(() => expect(fetchAndDownload).toHaveBeenNthCalledWith(
      1, '/api/session/session-a/plans/r01-stage1.md?branch_id=b-1', 'r01-stage1.md'))

    fireEvent.click(screen.getByTestId('plan-download-all'))
    await waitFor(() => expect(fetchAndDownload).toHaveBeenNthCalledWith(
      2, '/api/session/session-a/plans/download?branch_id=b-1', 'session-a_plans.zip',
      { method: 'POST', preferResponseFilename: true }))
  })

  it('hides plan downloads while the plan is a draft', () => {
    const plan = planDoc({ status: 'draft' })
    render(<PlanPanel session={session({ planDocs: [plan], activePlanKey: plan.key })} />)

    expect(screen.queryByTestId('plan-download')).not.toBeInTheDocument()
    expect(screen.queryByTestId('plan-download-all')).not.toBeInTheDocument()
  })

  it('labels a running chat or supplementary plan and hides the label for workflow plans', () => {
    const workflow = planDoc({ key: 'r02-plan', stage: 'full', status: 'executing' })
    for (const [stage, label] of [
      ['chat', 'Chat analysis'],
      ['supp', 'Supplementary analysis'],
    ] as const) {
      const side = planDoc({ key: `${stage}-001`, stage, status: 'executing' })
      const { unmount } = render(
        <PlanPanel session={session({ planDocs: [workflow, side], activePlanKey: 'r02-plan' })} />)
      expect(screen.getByText(`${stage}-001`)).toBeInTheDocument()
      expect(screen.getByTestId('plan-side-label')).toHaveTextContent(label)
      unmount()
    }
    render(<PlanPanel session={session({ planDocs: [workflow], activePlanKey: 'r02-plan' })} />)
    expect(screen.queryByTestId('plan-side-label')).toBeNull()
  })

  it('reports a failed plan download', async () => {
    const plan = planDoc()
    vi.mocked(fetchAndDownload).mockRejectedValueOnce(new Error('boom'))
    render(<PlanPanel session={session({ planDocs: [plan], activePlanKey: plan.key })} />)

    fireEvent.click(screen.getByTestId('plan-download'))

    expect(await screen.findByRole('alert')).toHaveTextContent('Plan download failed')
  })
})
