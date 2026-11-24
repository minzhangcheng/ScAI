import { act, renderHook } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'

import { usePlanReviewController } from '../usePlanReviewController'

const plan = {
  id: 'plan-1',
  phase: 'exploration',
  stage: 'full',
  body: 'Plan body',
  overview: '',
  steps: [],
  key_decision_points: [],
  expected_runtime: '',
  status: 'user_reviewing',
}

function renderController(overrides = {}) {
  return renderHook(() => usePlanReviewController({
    open: true,
    plan,
    dialogueHtml: '',
    phase: 'exploration',
    round: 1,
    stage: 'full',
    countdownSeconds: 30,
    onApprove: vi.fn().mockResolvedValue(undefined),
    onSkip: vi.fn().mockResolvedValue(undefined),
    onModify: vi.fn().mockResolvedValue(undefined),
    ...overrides,
  }))
}

describe('usePlanReviewController hard waits', () => {
  it('requires an explicit confirmation and hides automatic answers', async () => {
    const onApprove = vi.fn().mockResolvedValue(undefined)
    const onSkip = vi.fn().mockResolvedValue(undefined)
    const { result } = renderController({ hardWait: true, onApprove, onSkip })

    expect(result.current.hasCountdown).toBe(false)
    await act(async () => { await result.current.handleApprove() })
    expect(onApprove).not.toHaveBeenCalled()

    act(() => result.current.setHardWaitConfirmed(true))
    await act(async () => { await result.current.handleApprove() })
    expect(onApprove).toHaveBeenCalledWith(true)

    await act(async () => { await result.current.handleSkip() })
    expect(onSkip).not.toHaveBeenCalled()
  })

  it('keeps plain plan approval unconfirmed and unaffected', async () => {
    const onApprove = vi.fn().mockResolvedValue(undefined)
    const { result } = renderController({ onApprove })

    await act(async () => { await result.current.handleApprove() })

    expect(onApprove).toHaveBeenCalledWith(false)
  })
})
