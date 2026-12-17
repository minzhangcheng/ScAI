import { render, screen, waitFor } from '@testing-library/react'
import { useRef, useState } from 'react'
import { describe, expect, it, vi } from 'vitest'

import type { Message, Session } from '../../../stores/appStore'
import { PlanReviewDialog } from '../../PlanReviewDialog'
import type { PlanReviewData } from '../types'
import { useAnalysisPanelEffects } from '../useAnalysisPanelEffects'

const noop = vi.fn()

function session(): Session {
  const doc = {
    key: 'r02-x',
    round_number: 2,
    stage: 'stage1',
    direction: '',
    status: 'draft',
    markdown: '# R2 plan',
    done: 0,
    total: 2,
    revision_count: 0,
    created_at: '2026-12-16T00:00:00Z',
    approved_at: null,
    finished_at: null,
  }
  return {
    id: 'session-r02',
    name: 'session-r02',
    status: 'waiting_plan_review',
    currentRound: 2,
    createdAt: '2026-12-16T00:00:00Z',
    instruction: '',
    treatmentGroups: [],
    dataFiles: [],
    biochemistryIndicators: [],
    roundResults: [],
    activePlanKey: 'r02-x',
    planDocs: [doc],
  } as unknown as Session
}

function staleMessage(): Message {
  return {
    id: 'msg-r01-stage2',
    type: 'plan_review',
    timestamp: '2026-12-16T00:00:00Z',
    content: {
      plan: {
        key: 'r01-stage2',
        markdown: '# R1 stage 2',
        stage: 'stage2',
        round_number: 1,
        status: 'draft',
        is_revision: false,
      },
    },
  }
}

function Harness({ currentSession, messages }: { currentSession: Session; messages: Message[] }) {
  const [showPlanReviewDialog, setShowPlanReviewDialog] = useState(false)
  const [planReviewData, setPlanReviewData] = useState<PlanReviewData | null>(null)
  const lastPlanReviewMsgRef = useRef('')
  useAnalysisPanelEffects({
    currentSession,
    messages,
    wsConnected: true,
    wsConnect: null,
    roundSummaries: [],
    showFeedbackDialog: false,
    setShowFeedbackDialog: noop,
    setExpandedRound: noop,
    setFeedbackRoundData: noop,
    lastDialogRoundRef: { current: 0 },
    roundSupplementaryPendingRef: { current: false },
    isSupplementaryRunning: false,
    setIsSupplementaryRunning: noop,
    annotationGateData: null,
    annotationData: null,
    setAnnotationData: noop,
    showAnnotationDialog: false,
    setShowAnnotationDialog: noop,
    lastAnnotationMsgRef: { current: '' },
    showPlanReviewDialog,
    setShowPlanReviewDialog,
    setPlanReviewData,
    lastPlanReviewMsgRef,
    showExplorationDialog: false,
    setShowExplorationDialog: noop,
    setExplorationReportData: noop,
    lastExplorationMsgRef: { current: '' },
    isCurrentIntegrationGate: false,
    setShowIntegrationGateDialog: noop,
    setIntegrationGateData: noop,
    lastIntegrationMsgRef: { current: '' },
  } as unknown as Parameters<typeof useAnalysisPanelEffects>[0])
  return (
    <PlanReviewDialog
      open={showPlanReviewDialog}
      plan={planReviewData?.plan ?? null}
      dialogueHtml={planReviewData?.dialogue_html ?? ''}
      phase={planReviewData?.phase ?? ''}
      round={planReviewData?.round ?? 0}
      stage={planReviewData?.stage ?? ''}
      countdownSeconds={planReviewData?.wait_seconds ?? 0}
      onApprove={async () => {}}
      onSkip={async () => {}}
      onModify={async () => {}}
    />
  )
}

describe('PlanReviewDialog after reload', () => {
  it('opens the review dialog with the active draft after reload', async () => {
    render(<Harness currentSession={session()} messages={[staleMessage()]} />)
    expect(await screen.findByText('R2 plan')).toBeTruthy()
    expect(screen.queryByText(/R1 stage 2/)).toBeNull()
  })

  it('closes the review dialog when the active plan no longer has review data', async () => {
    const { rerender } = render(
      <Harness currentSession={session()} messages={[staleMessage()]} />
    )
    expect(await screen.findByText('R2 plan')).toBeTruthy()

    const withoutReviewData = {
      ...session(),
      activePlanKey: 'r03-y',
      planDocs: session().planDocs,
    } as unknown as Session
    rerender(
      <Harness currentSession={withoutReviewData} messages={[staleMessage()]} />
    )

    await waitFor(() => {
      expect(screen.queryByText('R2 plan')).toBeNull()
    })
  })
})
