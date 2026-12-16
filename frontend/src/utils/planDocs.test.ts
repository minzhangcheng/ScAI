import { describe, expect, it } from 'vitest'

import type { PlanReviewData } from '../components/analysisPanel/types'
import type { Message, PlanDocView } from '../stores/appStore'
import { selectPlanReviewData } from './planDocs'

function planContent(key: string): PlanReviewData {
  return {
    plan: {
      key,
      markdown: `# ${key}`,
      stage: 'stage1',
      round_number: 1,
      status: 'draft',
      is_revision: false,
    },
  }
}

function pr(key: string): Message {
  return {
    id: `msg-${key}`,
    type: 'plan_review',
    timestamp: '2026-12-16T00:00:00Z',
    content: planContent(key),
  }
}

function doc(key: string, overrides: Partial<PlanDocView> = {}): PlanDocView {
  return {
    key,
    round_number: 2,
    stage: 'stage1',
    direction: '',
    status: 'draft',
    markdown: '# R2',
    done: 0,
    total: 2,
    revision_count: 0,
    created_at: '2026-12-16T00:00:00Z',
    approved_at: null,
    finished_at: null,
    ...overrides,
  }
}

const rows: {
  name: string
  messages: Message[]
  session: { activePlanKey?: string | null; planDocs?: PlanDocView[] } | null
  expected: ReturnType<typeof selectPlanReviewData>
}[] = [
  {
    name: 'newest message is the active plan',
    messages: [pr('r01-stage2'), pr('r02-x')],
    session: { activePlanKey: 'r02-x', planDocs: [] },
    expected: { data: planContent('r02-x'), sourceId: 'msg-r02-x' },
  },
  {
    name: 'newest message is stale and the active draft is in planDocs',
    messages: [pr('r01-stage2')],
    session: { activePlanKey: 'r02-x', planDocs: [doc('r02-x')] },
    expected: {
      data: {
        plan: {
          key: 'r02-x',
          markdown: '# R2',
          stage: 'stage1',
          round_number: 2,
          status: 'draft',
          is_revision: false,
        },
        round: 2,
        stage: 'stage1',
      },
      sourceId: 'doc:r02-x:0',
    },
  },
  {
    name: 'newest message is stale and the active plan is not a draft',
    messages: [pr('r01-stage2')],
    session: { activePlanKey: 'r02-x', planDocs: [doc('r02-x', { status: 'approved' })] },
    expected: null,
  },
  {
    name: 'legacy session without an activePlanKey keeps the newest message',
    messages: [pr('r01-stage2')],
    session: { activePlanKey: null, planDocs: [] },
    expected: { data: planContent('r01-stage2'), sourceId: 'msg-r01-stage2' },
  },
  {
    name: 'no message falls back to the active draft',
    messages: [],
    session: { activePlanKey: 'r02-x', planDocs: [doc('r02-x')] },
    expected: {
      data: {
        plan: {
          key: 'r02-x',
          markdown: '# R2',
          stage: 'stage1',
          round_number: 2,
          status: 'draft',
          is_revision: false,
        },
        round: 2,
        stage: 'stage1',
      },
      sourceId: 'doc:r02-x:0',
    },
  },
]

describe('selectPlanReviewData', () => {
  it.each(rows)('$name', ({ messages, session, expected }) => {
    expect(selectPlanReviewData(messages, session)).toEqual(expected)
  })
})
