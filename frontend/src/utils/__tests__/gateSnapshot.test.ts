import { beforeEach, describe, expect, it } from 'vitest'

import { useAppStore, type Session } from '../../stores/appStore'
import type { Message } from '../../stores/domain'
import { mergeGateSnapshotFromMessage } from '../gateSnapshot'
import { prepareResponseIsStale } from '../gatePresentation'

it('rejects a prepare result older than the gate already visible when the request began', () => {
  const session = makeSession()
  for (const [storeVersion, gateVersion] of [[12, 10], [10, 12]]) {
    expect(prepareResponseIsStale({
      state_version: 11, instance_id: 'another-gate', presentation_revision: 1, lineage_id: 'main',
    }, {
      session, stateVersionAtRequest: storeVersion, currentStateVersion: storeVersion,
      currentProtocol: { ...session.gateProtocol!, stateVersion: gateVersion },
    })).toBe(true)
  }
})

function makeSession(overrides: Partial<Session> = {}): Session {
  return {
    id: 'session-1',
    name: 'gate snapshot',
    status: 'waiting_plan_review',
    currentRound: 2,
    createdAt: '2026-11-12T00:00:00Z',
    instruction: 'test',
    treatmentGroups: [],
    dataFiles: [],
    biochemistryIndicators: [],
    roundResults: [],
    gateProtocol: {
      gate: 'plan_review',
      instanceId: 'gate-0',
      mode: 'legacy',
      ready: true,
      questionRevision: 1,
      presentationRevision: 1,
    },
    escalations: [],
    ...overrides,
  } as Session
}

function message(type: Message['type'], content: Record<string, unknown>): Message {
  return {
    id: `msg-${type}`,
    type,
    content: content as Message['content'],
    timestamp: '2026-11-12T00:00:01Z',
  }
}

describe('mergeGateSnapshotFromMessage', () => {
  beforeEach(() => {
    useAppStore.setState({ currentSession: makeSession(), messages: [] })
  })

  it('applies a hard-wait plan message before state_sync arrives', () => {
    mergeGateSnapshotFromMessage(message('plan_review', {
      plan: { id: 'plan-1' },
      wait_seconds: -1,
      hard_wait: true,
      hard_wait_reason: 'reserved decision',
      requires_explicit_user: true,
      gate_instance_id: 'gate-9',
      presentation_revision: 4,
      plan_id: 'plan-1',
      deadline_at: new Date(Date.now() + 30_000).toISOString(),
    }))
    const protocol = useAppStore.getState().currentSession?.gateProtocol
    expect(protocol).toMatchObject({
      gate: 'plan_review',
      instanceId: 'gate-9',
      presentationRevision: 4,
      planId: 'plan-1',
      hardWait: true,
      requiresExplicitUser: true,
    })
    expect(protocol?.remainingSeconds).toBeGreaterThan(20)
  })

  it('merges the published gate protocol and escalation from the message', () => {
    mergeGateSnapshotFromMessage(message('plan_review', {
      wait_seconds: -1,
      escalation: {
        id: 'row-1',
        gate: 'plan_review',
        gate_instance_id: 'gate-9',
        context: 'gate',
        category: 'hard',
        status: 'open',
        mode: 'legacy',
        question_revision: 1,
        round_number: 2,
        stage: 'full',
        question: { text: 'Approve?', options: [] },
        hard_trigger: 'reserved_decision',
        cited_red_lines: [],
        free_text_followup_count: 0,
        mandate_version: 1,
        created_at: '2026-11-12T00:00:00Z',
      },
      gate_protocol: {
        gate: 'plan_review',
        instance_id: 'gate-9',
        mode: 'legacy',
        ready: true,
        question_revision: 1,
        presentation_revision: 4,
        plan_id: 'plan-1',
        wait_seconds: -1,
        deadline_at: null,
        remaining_seconds: null,
        hard_wait: true,
        hard_wait_reason: 'reserved decision',
        requires_explicit_user: true,
        paused: false,
        presentation_ready: false,
        origin_required: true,
      },
    }))
    const state = useAppStore.getState().currentSession
    expect(state?.gateProtocol?.hardWait).toBe(true)
    expect(state?.gateProtocol?.instanceId).toBe('gate-9')
    expect(state?.escalations?.map(row => row.id)).toEqual(['row-1'])
  })

  it('never lets a stale message overwrite a newer presentation', () => {
    useAppStore.setState({
      currentSession: makeSession({
        gateProtocol: {
          gate: 'plan_review',
          instanceId: 'gate-5',
          mode: 'legacy',
          ready: true,
          questionRevision: 1,
          presentationRevision: 5,
        },
      }),
    })
    mergeGateSnapshotFromMessage(message('plan_review', {
      wait_seconds: -1,
      hard_wait: true,
      gate_instance_id: 'gate-old',
      presentation_revision: 2,
    }))
    expect(useAppStore.getState().currentSession?.gateProtocol?.instanceId).toBe('gate-5')
    expect(useAppStore.getState().currentSession?.gateProtocol?.hardWait).toBeFalsy()
  })

  it('ignores messages without any gate snapshot', () => {
    mergeGateSnapshotFromMessage(message('status', { text: 'working' }))
    expect(useAppStore.getState().currentSession?.gateProtocol?.instanceId).toBe('gate-0')
  })
})

describe('versioned plan presentations', () => {
  it('keeps the visible revision when an older instance arrives late', () => {
    const current = makeSession({ restoreBranchId: 'main' })
    useAppStore.setState({ currentSession: current, stateVersion: 17, messages: [] })
    mergeGateSnapshotFromMessage(message('plan_review', {
      gate: 'plan_revision', lineage_id: 'main', state_version: 16,
      gate_instance_id: 'obsolete-gate', presentation_revision: 20,
      plan_id: 'obsolete-plan', plan: { id: 'obsolete-plan' }, wait_seconds: 30,
    }))
    expect(useAppStore.getState().currentSession?.gateProtocol).toEqual(current.gateProtocol)
  })

  it('uses the gate kind of a newer flat plan revision', () => {
    useAppStore.setState({
      currentSession: makeSession({ restoreBranchId: 'main' }), stateVersion: 17, messages: [],
    })
    mergeGateSnapshotFromMessage(message('plan_review', {
      gate: 'plan_revision', lineage_id: 'main', state_version: 18,
      gate_instance_id: 'new-gate', presentation_revision: 1,
      plan_id: 'revised-plan', plan: { id: 'revised-plan' }, wait_seconds: -1,
    }))
    expect(useAppStore.getState().currentSession?.gateProtocol).toMatchObject({
      gate: 'plan_revision', instanceId: 'new-gate', planId: 'revised-plan',
    })
  })
})

it('keeps the newest gate and its escalation when gate messages precede state sync', () => {
  useAppStore.setState({
    currentSession: makeSession({ restoreBranchId: 'main' }), stateVersion: 16, messages: [],
  })
  function presentation(version: number, id: string) {
    return message('plan_review', {
      gate: 'plan_review', state_version: version, lineage_id: 'main',
      plan: { id }, plan_id: id, gate_instance_id: id, presentation_revision: 1,
      escalation: {
        id: 'row-' + id, context: 'gate', gate: 'plan_review', gate_instance_id: id,
        category: 'hard', status: 'open', mode: 'manual',
        question: { text: id, options: [], chat_allowed: true },
      },
    })
  }
  mergeGateSnapshotFromMessage(presentation(19, 'new'))
  mergeGateSnapshotFromMessage(presentation(18, 'old'))
  const current = useAppStore.getState().currentSession
  expect(current?.gateProtocol?.instanceId).toBe('new')
  expect(current?.escalations?.map(row => row.id)).toEqual(['row-new'])
})
