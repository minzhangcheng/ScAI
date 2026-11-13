import { beforeEach, describe, expect, it } from 'vitest'

import { transformLoadResponse } from '../../../../utils/transformLoadResponse'
import { handleWebSocketMessage } from '../messageHandlers'
import { useAppStore, type Message, type Session } from '../../../../stores/appStore'

function session(): Session {
  return {
    id: 'session-1',
    name: 'Phase 1 WS',
    status: 'waiting_annotation',
    currentRound: 1,
    createdAt: '2026-11-12T00:00:00Z',
    instruction: 'test',
    treatmentGroups: [],
    dataFiles: [],
    biochemistryIndicators: [],
    roundResults: [],
    gateDecisionRecords: [],
    escalations: [],
  }
}

function context(sessionValue: Session) {
  return {
    session: sessionValue,
    attempt: 1,
    ws: {} as WebSocket,
    isCurrentAttempt: () => true,
    ownsSocketSession: () => true,
    stateSyncEpochRef: { current: 0 },
    addMessage: (message: Message) =>
      useAppStore.getState().addMessage(message),
  }
}

function event(payload: object): MessageEvent {
  return { data: JSON.stringify(payload) } as unknown as MessageEvent
}

describe('Phase 1 state_sync and notice hydration', () => {
  beforeEach(() => {
    const current = session()
    useAppStore.setState({
      currentSession: current,
      messages: [],
      stateVersion: 2,
      wsConnected: true,
      language: 'en',
    })
  })

  it('installs gate protocol, open escalation, and timer/user records', () => {
    const current = useAppStore.getState().currentSession!
    handleWebSocketMessage(event({
      type: 'state_sync',
      content: {
        change_type: 'gate_protocol_ready',
        version: 3,
        status: 'waiting_annotation',
        current_round: 1,
        analysis_phase: 'exploration',
        gate_protocol: {
          gate: 'annotation',
          instance_id: 'gate-1',
          mode: 'tiered',
          ready: true,
          question_revision: 2,
        },
        gate_decision_records: [{
          id: 'decision-1',
          gate: 'annotation',
          round_number: 1,
          stage: 'exploration',
          gate_instance_id: 'gate-1',
          actor: 'timer',
          mode: 'tiered',
          action: { accepted: 'pi_labels' },
          rationale: 'timeout',
          claim_ids: [],
          mandate_version: 1,
          snapshot_id: null,
          created_at: '2026-11-12T00:00:00Z',
        }],
        open_escalation: {
          id: 'row-1',
          gate: 'annotation',
          gate_instance_id: 'gate-1',
          round_number: 1,
          stage: 'exploration',
          question: {
            text: 'Accept labels?',
            options: [{ label: 'Accept', action: { action: 'confirm', overrides: [] } }],
            recommended: 0,
          },
          category: 'judgement',
          cited_red_lines: [],
          status: 'open',
          free_text_followup_count: 0,
          mode: 'tiered',
          mandate_version: 1,
          question_revision: 2,
          deadline_at: '2026-11-12T00:05:00Z',
          created_at: '2026-11-12T00:00:00Z',
        },
      },
    }), context(current))

    const updated = useAppStore.getState().currentSession!
    expect(updated.gateProtocol).toMatchObject({
      gate: 'annotation', instanceId: 'gate-1', mode: 'tiered', ready: true,
    })
    expect(updated.gateDecisionRecords).toHaveLength(1)
    expect(updated.gateDecisionRecords?.[0]?.actor).toBe('timer')
    expect(updated.escalations).toHaveLength(1)
    expect(updated.escalations?.[0]).toMatchObject({
      id: 'row-1', status: 'open', deadlineAt: '2026-11-12T00:05:00Z',
    })
  })

  it('hydrates authoritative closed statuses without inventing answered', () => {
    const current = useAppStore.getState().currentSession!
    handleWebSocketMessage(event({
      type: 'state_sync',
      content: {
        change_type: 'gate_timer_decided',
        version: 4,
        status: 'waiting_input',
        current_round: 1,
        analysis_phase: 'exploration',
        open_escalation: null,
        escalations: [{
          id: 'row-timed',
          gate: 'round_acceptance',
          gate_instance_id: 'gate-1',
          round_number: 1,
          stage: 'round',
          question: {
            text: 'Continue?',
            options: [{ label: 'Continue', action: { action: 'continue' } }],
          },
          category: 'judgement',
          cited_red_lines: [],
          status: 'timed_out',
          answered_by: 'timer',
          free_text_followup_count: 0,
          mode: 'tiered',
          mandate_version: 2,
          question_revision: 1,
          created_at: '2026-11-12T00:00:00Z',
        }],
      },
    }), context(current))
    const updated = useAppStore.getState().currentSession!
    expect(updated.escalations?.[0]).toMatchObject({
      id: 'row-timed',
      status: 'timed_out',
      answeredBy: 'timer',
    })
  })

  it('appends co-PI notices once without duplicating the record', () => {
    const current = useAppStore.getState().currentSession!
    const payload = {
      type: 'co_pi_gate_decision',
      content: {
        record: {
          id: 'decision-copi',
          gate: 'direction',
          round_number: 1,
          stage: 'exploration',
          actor: 'co_pi',
          mode: 'tiered',
          action: { pi_selected: [{ direction: 'A' }] },
          rationale: 'selected',
          claim_ids: [],
          mandate_version: 2,
          created_at: '2026-11-12T00:00:00Z',
        },
      },
      timestamp: '2026-11-12T00:00:00Z',
    }
    handleWebSocketMessage(event(payload), context(current))
    handleWebSocketMessage(event({ ...payload, id: 'second-notice' }), context(current))
    const store = useAppStore.getState()
    expect(store.currentSession?.gateDecisionRecords).toHaveLength(1)
    const notices = store.messages.filter(item => item.type === 'status')
    expect(notices).toHaveLength(1)
    expect(String(notices[0].content)).toContain('Co-PI recorded direction')
    expect(String(notices[0].content)).toContain('selected')
  })
  it('hydrates the same batch question on reload and live ready publication', () => {
    const current = useAppStore.getState().currentSession!
    const projection = { ready: true, escalation_id: 'batch-row', dispatch_id: 'dispatch', review_id: 'review',
      round_number: 1, stage: 'stage1', status: 'open', question_revision: 1,
      question: { text: 'Choose batch action', options: [{ label: 'Close', action: { control_action: 'close_review', continuation: 'end_analysis' } }] },
    }
    const loaded = transformLoadResponse({ id: current.id, status: 'waiting_input', batch_review_public: projection } as any)
    handleWebSocketMessage(event({ type: 'state_sync', content: {
      version: 3, status: 'waiting_input', batch_review_public: projection,
    } }), context(current))
    expect(useAppStore.getState().currentSession?.batchReviewPublic).toEqual(loaded.sessionUpdates.batchReviewPublic)
    expect(useAppStore.getState().currentSession?.batchReviewPublic).toMatchObject({ ready: true, dispatchId: 'dispatch', reviewId: 'review' })
  })

  it('installs structured read-only state and removes a previously active batch question', () => {
    const current = useAppStore.getState().currentSession!
    handleWebSocketMessage(event({ type: 'state_sync', content: {
      version: 3, status: 'completed', plan_format: 'structured', plan_read_only: true,
      round_loop_public: { read_only: true, phase: 'stopped' }, batch_review_public: null,
      escalations: [],
    } }), context(current))
    expect(useAppStore.getState().currentSession).toMatchObject({ planFormat: 'structured', planReadOnly: true,
      roundLoopPublic: { readOnly: true }, batchReviewPublic: null, escalations: [],
    })
  })

})
