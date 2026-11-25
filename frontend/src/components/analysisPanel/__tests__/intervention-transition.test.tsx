import { act, fireEvent, render, renderHook, screen, waitFor } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import { useAppStore, type Session } from '../../../stores/appStore'
import { TextInputDialog } from '../../TextInputDialog'
import { useAnalysisPanelInterventionActions } from '../actions/useAnalysisPanelInterventionActions'

const mocks = vi.hoisted(() => ({
  apiFetch: vi.fn(),
}))

vi.mock('../../../hooks/useApi', () => ({
  apiFetch: mocks.apiFetch,
  generateId: () => 'error-id',
}))

const activeSession: Session = {
  id: 'session-a',
  name: 'session-a',
  status: 'waiting_species_input',
  currentRound: 1,
  analysisPhase: 'exploration',
  createdAt: '2026-09-01T00:00:00Z',
  instruction: 'test',
  treatmentGroups: [],
  dataFiles: [],
  biochemistryIndicators: [],
  roundResults: [],
}

function options() {
  return {
    currentSession: activeSession,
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

describe('Intervention dialog transitions', () => {
  beforeEach(() => {
    mocks.apiFetch.mockReset()
    useAppStore.setState({
      currentSession: activeSession,
      speciesInputInfo: {
        source: 'pi_inference', suggestions: [], context: 'question',
        prompt_id: 'prompt-1',
      },
      llmFailureInfo: {
        agent: 'pi', model: 'test', llmServer: 'test', error: 'timeout',
        nodeName: 'pi_planning', generation: 2,
      },
    })
  })

  it('hides species input immediately and restores it with an actionable error', async () => {
    mocks.apiFetch.mockRejectedValue(new Error('species rejected'))
    const props = options()
    const { result } = renderHook(() => useAnalysisPanelInterventionActions(props))

    await act(async () => {
      await expect(result.current.handleSpeciesInput('Mus musculus')).rejects.toThrow(
        'species rejected',
      )
    })

    expect(props.setShowSpeciesInputDialog.mock.calls).toEqual([[false], [true]])
    expect(props.clearSpeciesInputState).not.toHaveBeenCalled()
    expect(props.addMessage).toHaveBeenCalledWith(expect.objectContaining({
      type: 'error', content: expect.stringContaining('species rejected'),
    }))
  })

  it('sends an explicit skip without text and with a stable request id', async () => {
    mocks.apiFetch.mockResolvedValue({ success: true })
    const props = options()
    const { result } = renderHook(() => useAnalysisPanelInterventionActions(props))

    await act(async () => {
      await result.current.handleSpeciesSkip()
    })

    const [, init] = mocks.apiFetch.mock.calls[0]
    const body = JSON.parse(init.body as string)
    expect(body).toMatchObject({
      action: 'skip', prompt_id: 'prompt-1',
    })
    expect(body.input).toBeUndefined()
    expect(body.client_request_id).toBeTruthy()
    expect(props.clearSpeciesInputState).toHaveBeenCalled()
  })

  it('renders a real skip button for the species dialog', async () => {
    const onSkip = vi.fn().mockResolvedValue(undefined)
    render(
      <TextInputDialog
        title="Species"
        description="question"
        language="en"
        countdownSeconds={-1}
        onSubmit={vi.fn()}
        onSkip={onSkip}
        skipLabel="Skip"
      />,
    )

    fireEvent.click(screen.getByRole('button', { name: /skip/i }))
    await waitFor(() => expect(onSkip).toHaveBeenCalledTimes(1))
  })

  it('hides an LLM intervention immediately and restores it on rejection', async () => {
    mocks.apiFetch.mockRejectedValue(new Error('stale generation'))
    const props = options()
    const { result } = renderHook(() => useAnalysisPanelInterventionActions(props))

    await act(async () => {
      await result.current.handleLlmRetry()
    })

    expect(props.setShowLlmTimeoutDialog.mock.calls).toEqual([[false], [true]])
    expect(props.addMessage).toHaveBeenCalledWith(expect.objectContaining({
      type: 'error', content: expect.stringContaining('stale generation'),
    }))
  })
})
