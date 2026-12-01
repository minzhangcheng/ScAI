import { act, fireEvent, render, renderHook, screen } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import LlmTimeoutDialog from '../LlmTimeoutDialog'
import { useAppStore, type Message, type Session } from '../../stores/appStore'
import { handleWebSocketMessage } from '../../hooks/api/websocket/messageHandlers'
import { transformLoadResponse } from '../../utils/transformLoadResponse'
import { useAnalysisPanelInterventionActions } from '../analysisPanel/actions/useAnalysisPanelInterventionActions'

const mocks = vi.hoisted(() => ({ apiFetch: vi.fn() }))
vi.mock('../../hooks/useApi', () => ({
  apiFetch: mocks.apiFetch,
  generateId: () => 'error-id',
}))

const detail = [
  'Round 1 has no usable AnnData checkpoint.',
  'Recorded executions after the last eligible Round 1 receipt: 3.',
  'Retry: recapture from the current live kernel object.',
].join('\n')

function dialogProps(language: 'en' | 'zh') {
  return {
    open: true,
    llmFailureInfo: {
      agent: 'bioinformatics',
      model: '',
      llmServer: '',
      error: detail,
      nodeName: 'planning_dialogue',
      generation: 1,
      failureKind: 'foundation_checkpoint_unavailable',
      questionToken: 'token-foundation',
    },
    timeRemaining: 0,
    hasCountdown: false,
    language,
    onRetry: vi.fn(),
    onSkip: vi.fn(),
    onTerminate: vi.fn(),
    onModifyAgent: vi.fn(),
    onClose: vi.fn(),
  }
}

function session(): Session {
  return {
    id: 'session-1',
    name: 'Foundation',
    status: 'waiting_input',
    currentRound: 1,
    createdAt: '2026-12-01T00:00:00Z',
    instruction: 'test',
    treatmentGroups: [],
    dataFiles: [],
    biochemistryIndicators: [],
    roundResults: [],
  }
}

function wsContext(value: Session) {
  return {
    session: value,
    attempt: 1,
    ws: {} as WebSocket,
    isCurrentAttempt: () => true,
    ownsSocketSession: () => true,
    stateSyncEpochRef: { current: 0 },
    addMessage: (message: Message) => useAppStore.getState().addMessage(message),
  }
}

function event(payload: object): MessageEvent {
  return { data: JSON.stringify(payload) } as unknown as MessageEvent
}

function actionOptions() {
  return {
    currentSession: session(),
    clearExplorationFailedState: vi.fn(),
    clearSpeciesInputState: vi.fn(),
    setShowSpeciesInputDialog: vi.fn(),
    setShowLlmTimeoutDialog: vi.fn(),
    setShowStopDialog: vi.fn(),
    handleStop: vi.fn(),
    annotationData: null,
    annotationGateData: null,
    setAnnotationData: vi.fn(),
    setShowAnnotationDialog: vi.fn(),
    integrationGateData: null,
    setShowIntegrationGateDialog: vi.fn(),
    explorationReportData: null,
    setShowExplorationDialog: vi.fn(),
    feedbackRoundData: null,
    setShowFeedbackDialog: vi.fn(),
    setShowPlanReviewDialog: vi.fn(),
    wsConnect: vi.fn(),
    maxExplorationRound: 1,
    addMessage: vi.fn(),
  }
}

describe('Foundation checkpoint decision dialog', () => {
  beforeEach(() => {
    mocks.apiFetch.mockReset()
    mocks.apiFetch.mockResolvedValue({ success: true })
    useAppStore.setState({
      currentSession: session(),
      messages: [],
      stateVersion: 2,
      wsConnected: true,
      language: 'en',
      llmFailureInfo: null,
      showLlmTimeoutDialog: false,
    })
  })

  it.each(['en', 'zh'] as const)('shows consequences and the three actions in %s', (language) => {
    const input = dialogProps(language)
    render(<LlmTimeoutDialog {...input} />)

    const title = language === 'en'
      ? 'Round 1 checkpoint unavailable'
      : '第一轮 checkpoint 不可用'
    expect(screen.getByRole('dialog', { name: title })).toBeTruthy()
    expect(screen.getByRole('note').textContent).toContain('Recorded executions after the last eligible Round 1 receipt')
    expect(screen.queryByRole('button', { name: /Modify Agent|修改 Agent/ })).toBeNull()

    const labels = language === 'en'
      ? ['Recapture checkpoint', 'Continue without checkpoint', 'Stop and write report']
      : ['重新捕获 checkpoint', '不使用 checkpoint 继续', '停止并写报告']
    for (const [index, callback] of [input.onRetry, input.onSkip, input.onTerminate].entries()) {
      fireEvent.click(screen.getByRole('button', { name: labels[index] }))
      expect(callback).toHaveBeenCalledOnce()
    }
  })

  it('maps question_token over websocket state_sync', () => {
    handleWebSocketMessage(event({
      type: 'state_sync',
      content: {
        change_type: 'llm_failure',
        version: 3,
        status: 'waiting_input',
        current_round: 1,
        llm_failure_info: {
          agent: 'bioinformatics',
          model: '',
          llm_server: '',
          error: detail,
          failure_kind: 'foundation_checkpoint_unavailable',
          question_token: 'token-ws',
          node_name: 'planning_dialogue',
          generation: 1,
        },
      },
    }), wsContext(session()))

    expect(useAppStore.getState().llmFailureInfo?.questionToken).toBe('token-ws')
  })

  it('maps question_token from the page-load response', () => {
    const updates = transformLoadResponse({
      status: 'waiting_input',
      wait_input_reason: 'llm_failure',
      llm_failure_info: {
        agent: 'bioinformatics',
        model: '',
        llm_server: '',
        error: detail,
        failure_kind: 'foundation_checkpoint_unavailable',
        question_token: 'token-load',
        node_name: 'planning_dialogue',
        generation: 1,
      },
    } as never)

    expect(updates.storeUpdates.llmFailureInfo?.questionToken).toBe('token-load')
  })

  it.each(['retry', 'skip', 'terminate'] as const)(
    'sends questionToken for %s', async (action) => {
      const info = {
        agent: 'bioinformatics', model: '', llmServer: '', error: detail,
        failureKind: 'foundation_checkpoint_unavailable',
        questionToken: 'token-action', nodeName: 'planning_dialogue', generation: 1,
      }
      useAppStore.setState({ llmFailureInfo: info })
      const props = actionOptions()
      const { result } = renderHook(() => useAnalysisPanelInterventionActions(props))

      await act(async () => {
        if (action === 'retry') await result.current.handleLlmRetry()
        else if (action === 'skip') await result.current.handleLlmSkip()
        else await result.current.handleLlmTerminate()
      })

      const [, init] = mocks.apiFetch.mock.calls[0]
      expect(JSON.parse(init.body).question_token).toBe('token-action')
      expect(JSON.parse(init.body).action).toBe(action)
    },
  )
})
