import { beforeEach, describe, expect, it, vi } from 'vitest'

import type { Message, PlanDocView, Session } from '../../../../stores/appStore'
import { useAppStore } from '../../../../stores/appStore'
import { handleWebSocketMessage } from '../messageHandlers'
import type { MessageHandlerContext } from '../types'
import { activePlanDoc } from '../../../../utils/planDocs'

function planDoc(overrides: Partial<PlanDocView> = {}): PlanDocView {
  return {
    key: 'r01-stage1',
    round_number: 1,
    stage: 'stage1',
    direction: '',
    status: 'draft',
    markdown: '# Plan',
    done: 0,
    total: 0,
    revision_count: 0,
    created_at: '2026-12-11T09:00:00',
    approved_at: null,
    finished_at: null,
    change: 'created',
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

function context(sessionValue: Session): MessageHandlerContext {
  return {
    session: sessionValue,
    attempt: 1,
    ws: { close: vi.fn() } as unknown as WebSocket,
    isCurrentAttempt: () => true,
    ownsSocketSession: () => true,
    stateSyncEpochRef: { current: 0 },
    addMessage: vi.fn(),
  }
}

function planUpdated(content: PlanDocView, sessionValue: Session): void {
  handleWebSocketMessage(
    {
      data: JSON.stringify({
        id: 'plan-event-1',
        type: 'plan_updated',
        agent: 'pi',
        content,
        timestamp: '2026-12-11T09:01:00',
      }),
    } as MessageEvent,
    context(sessionValue),
  )
}

const visibleMessages: Message[] = [{
  id: 'm1',
  type: 'message',
  content: 'existing message',
  timestamp: '2026-12-11T09:00:30',
}]

describe('handleWebSocketMessage plan_updated', () => {
  beforeEach(() => {
    useAppStore.setState({
      currentSession: session(),
      messages: visibleMessages,
      language: 'en',
    })
  })

  it('merges the plan document into the session without adding a message', () => {
    const current = session()
    const addMessage = vi.fn()
    useAppStore.setState({ currentSession: current, messages: visibleMessages })

    const doc = planDoc({ markdown: '# New plan', total: 5 })
    handleWebSocketMessage(
      {
        data: JSON.stringify({
          id: 'plan-event-1',
          type: 'plan_updated',
          agent: 'pi',
          content: doc,
          timestamp: '2026-12-11T09:01:00',
        }),
      } as MessageEvent,
      { ...context(current), addMessage },
    )

    const stored = useAppStore.getState().currentSession
    expect(stored?.planDocs).toEqual([doc])
    expect(stored?.activePlanKey).toBe('r01-stage1')
    expect(useAppStore.getState().messages).toEqual(visibleMessages)
    expect(addMessage).not.toHaveBeenCalled()
  })

  it('replaces an existing plan document by key and preserves order', () => {
    const first = planDoc({ key: 'r01-stage1', markdown: '# old r01', status: 'draft' })
    const second = planDoc({ key: 'r02-stage1', markdown: '# r02', round_number: 2 })
    const current = session({
      planDocs: [first, second],
      activePlanKey: 'r02-stage1',
    })
    useAppStore.setState({ currentSession: current, messages: visibleMessages })

    const revised = planDoc({
      key: 'r01-stage1',
      markdown: '# revised r01',
      status: 'approved',
      revision_count: 1,
      change: 'approved',
    })
    planUpdated(revised, current)

    const stored = useAppStore.getState().currentSession
    expect(stored?.planDocs).toEqual([revised, second])
    expect(stored?.activePlanKey).toBe('r01-stage1')
    expect(useAppStore.getState().messages).toEqual(visibleMessages)
  })

  it('keeps the workflow plan active when a chat or supplementary plan updates', () => {
    for (const stage of ['chat', 'supp']) {
      const workflow = planDoc({ key: 'r02-plan', stage: 'full', status: 'executing' })
      const current = session({ planDocs: [workflow], activePlanKey: 'r02-plan' })
      useAppStore.setState({ currentSession: current, messages: visibleMessages })
      const side = planDoc({ key: `${stage}-001`, stage, status: 'executing', change: 'tick' })

      planUpdated(side, current)

      const next = useAppStore.getState().currentSession!
      expect(next.activePlanKey).toBe('r02-plan')
      expect(next.planDocs!.map((doc) => doc.key)).toEqual(['r02-plan', `${stage}-001`])
      expect(activePlanDoc(next)?.key).toBe(`${stage}-001`)
      planUpdated({ ...side, status: 'finished', change: 'finished' }, next)
      const after = useAppStore.getState().currentSession!
      expect(after.activePlanKey).toBe('r02-plan')
      expect(activePlanDoc(after)?.key).toBe('r02-plan')
    }
  })
})
