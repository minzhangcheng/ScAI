import { describe, expect, it } from 'vitest'

import { transformLoadResponse } from './transformLoadResponse'
import type { SessionLoadResponse } from '../types'

describe('Phase 1 REST hydration', () => {
  it('maps mandate, escalation, records, and ready protocol from a session load', () => {
    const response: SessionLoadResponse = {
      session_id: 'session-1',
      name: 'Phase 1',
      status: 'waiting_annotation',
      current_round: 1,
      created_at: '2026-11-12T00:00:00Z',
      initial_instruction: 'Study X',
      treatment_groups: [],
      data_files: [],
      biochemistry_indicators: [],
      round_results: [],
      publication_figures: [],
      publication_tables: [],
      research_mandate: {
        version: 4,
        objective_id: 'objective',
        objective: 'Study X',
        constraints: ['bounded'],
        red_lines: [{ id: 'r1', text: 'no merge' }],
        reserved_decisions: ['annotation'],
        autonomy: 'manual',
        soft_escalation_timeout_seconds: 30,
        updated_at: '2026-11-12T00:00:00Z',
      },
      escalations: [{
        id: 'row-1',
        context: 'gate',
        gate: 'annotation',
        gate_instance_id: 'gate-1',
        round_number: 1,
        stage: 'exploration',
        question: {
          text: 'Accept labels?',
          options: [{
            label: 'Accept',
            action: { action: 'confirm', overrides: [] },
          }],
          recommended: 0,
        },
        category: 'judgement',
        cited_red_lines: [],
        status: 'open',
        free_text_followup_count: 0,
        mode: 'manual',
        mandate_version: 4,
        question_revision: 1,
        timeout_source: 'round_wait',
        timeout_seconds: 45,
        captured_round_wait_seconds: 45,
        deadline_at: '2026-11-12T00:05:00Z',
        created_at: '2026-11-12T00:00:00Z',
      }],
      gate_decision_records: [{
        id: 'decision-1',
        gate: 'annotation',
        round_number: 1,
        stage: 'exploration',
        actor: 'user',
        mode: 'manual',
        action: { overrides: [] },
        rationale: 'confirmed',
        claim_ids: [],
        mandate_version: 4,
        snapshot_id: 'snap-1',
        created_at: '2026-11-12T00:00:00Z',
      }],
      gate_protocol: {
        gate: 'annotation',
        instance_id: 'gate-1',
        mode: 'manual',
        ready: true,
        question_revision: 1,
      },
    }

    const { sessionUpdates } = transformLoadResponse(response)
    expect(sessionUpdates.researchMandate).toMatchObject({
      version: 4,
      objectiveId: 'objective',
      autonomy: 'manual',
    })
    expect(sessionUpdates.escalations?.[0]).toMatchObject({
      id: 'row-1',
      gateInstanceId: 'gate-1',
      timeoutSource: 'round_wait',
      timeoutSeconds: 45,
      capturedRoundWaitSeconds: 45,
      deadlineAt: '2026-11-12T00:05:00Z',
    })
    expect(sessionUpdates.gateDecisionRecords?.[0]).toMatchObject({
      actor: 'user',
      snapshotId: 'snap-1',
      mandateVersion: 4,
    })
    expect(sessionUpdates.gateProtocol).toMatchObject({
      gate: 'annotation',
      instanceId: 'gate-1',
      mode: 'manual',
      ready: true,
    })
  })
})
