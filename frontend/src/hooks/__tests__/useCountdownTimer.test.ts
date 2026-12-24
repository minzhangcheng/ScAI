import { act, renderHook } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { resolveDeadline, useCountdownTimer } from '../useCountdownTimer'

describe('resolveDeadline', () => {
  const now = Date.parse('2026-12-21T05:00:00Z')

  it('prefers a valid server deadline and rounds partial seconds up', () => {
    const deadlineAt = new Date(now + 1_200).toISOString()
    expect(resolveDeadline(deadlineAt, 300, now)).toEqual({
      deadlineMs: now + 1_200,
      remainingSeconds: 2,
    })
  })

  it('keeps an expired server deadline at zero remaining', () => {
    const deadlineAt = new Date(now - 1_000).toISOString()
    expect(resolveDeadline(deadlineAt, 300, now)).toEqual({
      deadlineMs: now - 1_000,
      remainingSeconds: 0,
    })
  })

  it('falls back to the local countdown for missing or unreadable deadlines', () => {
    expect(resolveDeadline(null, 5, now)).toEqual({
      deadlineMs: now + 5_000,
      remainingSeconds: 5,
    })
    expect(resolveDeadline('not-a-timestamp', 5, now)).toEqual({
      deadlineMs: now + 5_000,
      remainingSeconds: 5,
    })
  })

  it('returns zero for a non-positive countdown', () => {
    const deadlineAt = new Date(now + 5_000).toISOString()
    expect(resolveDeadline(deadlineAt, 0, now)).toEqual({
      deadlineMs: 0,
      remainingSeconds: 0,
    })
  })
})

describe('useCountdownTimer', () => {
  afterEach(() => {
    vi.useRealTimers()
    vi.restoreAllMocks()
  })

  it('prefers the server deadline over the configured countdown', () => {
    vi.useFakeTimers()
    vi.setSystemTime(new Date('2026-12-21T05:00:00Z'))
    const deadlineAt = new Date(Date.now() + 355_000).toISOString()

    const { result } = renderHook(() => useCountdownTimer({
      countdownSeconds: 360,
      deadlineAt,
      onExpire: vi.fn(),
    }))

    expect(result.current.timeRemaining).toBe(355)
  })

  it('shows five minutes for a 300 s deadline and expires before the server buffer', () => {
    vi.useFakeTimers()
    vi.setSystemTime(new Date('2026-12-21T05:00:00Z'))
    const deadlineAt = new Date(Date.now() + 300_000).toISOString()
    const onExpire = vi.fn()

    const { result } = renderHook(() => useCountdownTimer({
      countdownSeconds: 300,
      deadlineAt,
      onExpire,
    }))

    expect(result.current.timeRemaining).toBe(300)
    act(() => { vi.advanceTimersByTime(299_000) })
    expect(result.current.timeRemaining).toBe(1)
    expect(onExpire).not.toHaveBeenCalled()
    act(() => { vi.advanceTimersByTime(1_000) })
    expect(result.current.timeRemaining).toBe(0)
    expect(onExpire).toHaveBeenCalledTimes(1)
  })

  it('keeps the server deadline when the page is reopened', () => {
    vi.useFakeTimers()
    vi.setSystemTime(new Date('2026-12-21T05:00:00Z'))
    const deadlineAt = new Date(Date.now() + 10_000).toISOString()
    const onExpire = vi.fn()

    const first = renderHook(() => useCountdownTimer({
      countdownSeconds: 300,
      deadlineAt,
      onExpire,
    }))
    expect(first.result.current.timeRemaining).toBe(10)
    act(() => { vi.advanceTimersByTime(4_000) })
    expect(first.result.current.timeRemaining).toBe(6)
    first.unmount()

    const reopened = renderHook(() => useCountdownTimer({
      countdownSeconds: 300,
      deadlineAt,
      onExpire,
    }))
    expect(reopened.result.current.timeRemaining).toBe(6)

    act(() => { vi.advanceTimersByTime(6_000) })
    expect(reopened.result.current.timeRemaining).toBe(0)
    expect(onExpire).toHaveBeenCalledTimes(1)
  })

  it('falls back to the configured countdown without a server deadline', () => {
    vi.useFakeTimers()
    const { result } = renderHook(() => useCountdownTimer({ countdownSeconds: 5 }))

    expect(result.current.timeRemaining).toBe(5)
    act(() => { vi.advanceTimersByTime(2_000) })
    expect(result.current.timeRemaining).toBe(3)
  })
})
