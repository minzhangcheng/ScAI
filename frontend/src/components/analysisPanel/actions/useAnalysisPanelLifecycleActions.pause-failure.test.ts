import { act, renderHook } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import { useAppStore, type Session } from '../../../stores/appStore'
import { useAnalysisPanelLifecycleActions } from './useAnalysisPanelLifecycleActions'

const currentSession: Session = {
  id: 'pause-failure-session',
  name: 'Pause failure session',
  status: 'running',
  currentRound: 1,
  createdAt: '2026-11-25T00:00:00Z',
  instruction: '',
  treatmentGroups: [],
  dataFiles: [],
  biochemistryIndicators: [],
  roundResults: [],
}

function options(overrides: Record<string, unknown> = {}) {
  return {
    currentSession,
    language: 'en',
    isForwardResumeBlocked: () => false,
    addMessage: vi.fn(),
    resumeAnalysis: vi.fn().mockResolvedValue(undefined),
    continueRound: vi.fn().mockResolvedValue(undefined),
    pauseAnalysis: vi.fn().mockResolvedValue(undefined),
    stopAnalysis: vi.fn().mockResolvedValue(undefined),
    wsConnected: true,
    wsConnect: vi.fn(),
    setShowFeedbackDialog: vi.fn(),
    setStopping: vi.fn(),
    setShowStopDialog: vi.fn(),
    ...overrides,
  }
}

describe('pause failure messages', () => {
  beforeEach(() => {
    useAppStore.setState({ currentSession })
  })

  it('shows the retryable lock-timeout refusal in both languages', async () => {
    const english = options({
      pauseAnalysis: vi.fn().mockResolvedValue({
        applied: false,
        reason: 'pause_not_acquired',
      }),
    })
    const englishHook = renderHook(
      () => useAnalysisPanelLifecycleActions(english),
    )
    await act(async () => {
      await englishHook.result.current.handlePause()
    })
    expect(english.addMessage).toHaveBeenCalledWith(expect.objectContaining({
      type: 'error',
      content: 'Pause did not take effect because the analysis is still at a '
        + 'step that cannot be interrupted. It is still running; try again '
        + 'shortly.',
    }))

    const chinese = options({
      language: 'zh',
      pauseAnalysis: vi.fn().mockResolvedValue({
        applied: false,
        reason: 'pause_not_acquired',
      }),
    })
    const chineseHook = renderHook(
      () => useAnalysisPanelLifecycleActions(chinese),
    )
    await act(async () => {
      await chineseHook.result.current.handlePause()
    })
    expect(chinese.addMessage).toHaveBeenCalledWith(expect.objectContaining({
      type: 'error',
      content: '暂停未生效：分析仍处在无法中断的步骤。分析仍在运行，请稍后重试。',
    }))
  })

  it('shows the refused session-save failure in both languages', async () => {
    const saveFailure = () => Object.assign(new Error('disk full'), {
      code: 'session_state_save_failed',
    })
    const english = options({
      pauseAnalysis: vi.fn().mockRejectedValue(saveFailure()),
    })
    const englishHook = renderHook(
      () => useAnalysisPanelLifecycleActions(english),
    )
    await act(async () => {
      await englishHook.result.current.handlePause()
    })
    expect(english.addMessage).toHaveBeenCalledWith(expect.objectContaining({
      type: 'error',
      content: 'Pause could not be saved, so the session was left unchanged '
        + 'and the analysis keeps running.',
    }))

    const chinese = options({
      language: 'zh',
      pauseAnalysis: vi.fn().mockRejectedValue(saveFailure()),
    })
    const chineseHook = renderHook(
      () => useAnalysisPanelLifecycleActions(chinese),
    )
    await act(async () => {
      await chineseHook.result.current.handlePause()
    })
    expect(chinese.addMessage).toHaveBeenCalledWith(expect.objectContaining({
      type: 'error',
      content: '暂停状态未能保存，会话保持原状，分析仍在运行。',
    }))
  })
})
