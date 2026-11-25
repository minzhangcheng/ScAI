import { beforeEach, describe, expect, it } from 'vitest'

import { handleWebSocketMessage } from '../../hooks/api/websocket/messageHandlers'
import { useAppStore, type Session } from '../../stores/appStore'
import type { CohortDeclarationSummary } from '../../stores/domain'
import type { SessionLoadResponse } from '../../types'
import { transformLoadResponse } from '../transformLoadResponse'

// The one bounded projection is shared by load and live state_sync. Only
// literal true/false are verdicts; absent, null and malformed are unknown.
const RAW_DECLARATIONS = [
  {
    id: 'verified', plan_id: 'plan-1', plan_version: 'plan-1', scope: 'full',
    labels_verified: true, labels_source_changed: true,
  },
  {
    id: 'unverified', plan_id: 'plan-1', plan_version: 'plan-1', scope: 'full',
    labels_verified: false, labels_source_changed: false,
  },
  {
    id: 'unknown', plan_id: 'plan-1', plan_version: 'plan-1', scope: 'full',
    labels_verified: null, labels_source_changed: null,
  },
  { id: 'legacy', plan_id: 'plan-1', plan_version: 'plan-1', scope: 'full' },
  {
    id: 'malformed', plan_id: 'plan-1', plan_version: 'plan-1', scope: 'full',
    labels_verified: 'true', labels_source_changed: 1,
  },
]

const EXPECTED = [
  [true, true],
  [false, false],
  [null, null],
  [null, null],
  [null, null],
]

function labelProjection(declarations: CohortDeclarationSummary[] | undefined) {
  return declarations?.map(item => [item.labelsVerified, item.labelsSourceChanged])
}

function session(): Session {
  return {
    id: 'session-1',
    name: 'R6 cohort labels',
    status: 'waiting_annotation',
    currentRound: 1,
    createdAt: '2026-11-25T00:00:00Z',
    instruction: 'test',
    treatmentGroups: [],
    dataFiles: [],
    biochemistryIndicators: [],
    roundResults: [],
    gateDecisionRecords: [],
    escalations: [],
  }
}

describe('cohort label projection', () => {
  beforeEach(() => {
    useAppStore.setState({
      currentSession: session(),
      stateVersion: 2,
      wsConnected: true,
    })
  })

  it('maps the tri-state fields on a real load', () => {
    const data = {
      cohort_declarations: RAW_DECLARATIONS,
    } as unknown as SessionLoadResponse

    const result = transformLoadResponse(data)

    expect(labelProjection(result.sessionUpdates.cohortDeclarations)).toEqual(EXPECTED)
  })

  it('maps the same tri-state fields on a live state_sync', () => {
    handleWebSocketMessage(
      {
        data: JSON.stringify({
          type: 'state_sync',
          content: { version: 3, cohort_declarations: RAW_DECLARATIONS },
        }),
      } as unknown as MessageEvent,
      {
        session: useAppStore.getState().currentSession!,
        attempt: 1,
        ws: {} as WebSocket,
        isCurrentAttempt: () => true,
        ownsSocketSession: () => true,
        stateSyncEpochRef: { current: 0 },
        addMessage: useAppStore.getState().addMessage,
      },
    )

    expect(
      labelProjection(useAppStore.getState().currentSession?.cohortDeclarations),
    ).toEqual(EXPECTED)
  })
})
