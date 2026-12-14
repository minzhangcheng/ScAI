import { describe, expect, it } from 'vitest'

import type { PlanDocView, Session } from '../../stores/appStore'
import { activePlanDoc, upsertPlanDoc } from '../planDocs'

function doc(key: string, overrides: Partial<PlanDocView> = {}): PlanDocView {
  return {
    key,
    round_number: 1,
    stage: 'stage1',
    direction: '',
    status: 'draft',
    markdown: `# ${key}`,
    done: 0,
    total: 0,
    revision_count: 0,
    created_at: '2026-12-11T09:00:00',
    approved_at: null,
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

describe('upsertPlanDoc', () => {
  it('seeds an empty list and appends new keys in order', () => {
    const first = doc('r01-stage1')
    const second = doc('r02-stage1')

    expect(upsertPlanDoc(undefined, first)).toEqual([first])
    expect(upsertPlanDoc([first], second)).toEqual([first, second])
  })

  it('replaces the document with the same key in place and keeps order', () => {
    const first = doc('r01-stage1')
    const second = doc('r02-stage1')
    const replaced = doc('r01-stage1', {
      markdown: '# revised plan',
      revision_count: 1,
      status: 'approved',
      done: 2,
      total: 3,
    })

    const docs = upsertPlanDoc([first, second], replaced)

    expect(docs).toEqual([replaced, second])
    expect(docs[0]).not.toBe(first)
    expect(docs[1]).toBe(second)
  })
})

describe('activePlanDoc', () => {
  const older = doc('r01-stage1', { status: 'approved' })
  const superseded = doc('r02-stage1', { status: 'superseded' })
  const latest = doc('r03-stage1', { status: 'executing' })

  it('returns the document named by activePlanKey', () => {
    const active = activePlanDoc(session({
      planDocs: [older, superseded, latest],
      activePlanKey: 'r01-stage1',
    }))

    expect(active).toBe(older)
  })

  it('falls back to the last non-superseded document without an active key', () => {
    expect(activePlanDoc(session({ planDocs: [older, superseded, latest] }))).toBe(latest)
    expect(activePlanDoc(session({
      planDocs: [older, superseded, latest],
      activePlanKey: null,
    }))).toBe(latest)
    expect(activePlanDoc(session({
      planDocs: [older, superseded, latest],
      activePlanKey: '',
    }))).toBe(latest)
  })

  it('falls back when the active key belongs to another lineage', () => {
    const active = activePlanDoc(session({
      planDocs: [older, superseded, latest],
      activePlanKey: 'missing-key',
    }))

    expect(active).toBe(latest)
  })

  it('returns null when no plan exists or every plan is superseded', () => {
    expect(activePlanDoc(session())).toBeNull()
    expect(activePlanDoc(session({ planDocs: [superseded] }))).toBeNull()
  })

  it('shows a running side plan, then returns to the workflow plan', () => {
    const chat = doc('chat-001', { stage: 'chat', status: 'executing' })
    const supp = doc('supp-001', { stage: 'supp', status: 'approved' })
    const chatDone = doc('chat-001', { stage: 'chat', status: 'finished' })
    const suppDone = doc('supp-001', { stage: 'supp', status: 'finished' })
    const active = { activePlanKey: 'r01-stage1' }
    expect(activePlanDoc(session({ planDocs: [older, chat], ...active }))).toBe(chat)
    expect(activePlanDoc(session({ planDocs: [older, chat, supp], ...active }))).toBe(supp)
    expect(activePlanDoc(session({ planDocs: [older, chat, suppDone], ...active }))).toBe(chat)
    expect(activePlanDoc(session({ planDocs: [older, chatDone, suppDone], ...active }))).toBe(older)
    expect(activePlanDoc(session({ planDocs: [older, chatDone], activePlanKey: 'chat-001' }))).toBe(older)
    expect(activePlanDoc(session({ planDocs: [chatDone] }))).toBeNull()
  })
})
