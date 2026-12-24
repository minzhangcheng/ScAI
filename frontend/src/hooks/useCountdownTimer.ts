import { useState, useEffect, useRef } from 'react'

export function resolveDeadline(
  deadlineAt: string | null | undefined,
  countdownSeconds: number,
  now: number = Date.now(),
): { deadlineMs: number; remainingSeconds: number } {
  if (!(countdownSeconds > 0)) {
    return { deadlineMs: 0, remainingSeconds: 0 }
  }
  const parsed = deadlineAt ? Date.parse(deadlineAt) : Number.NaN
  if (Number.isFinite(parsed)) {
    return {
      deadlineMs: parsed,
      remainingSeconds: Math.max(0, Math.ceil((parsed - now) / 1000)),
    }
  }
  return {
    deadlineMs: now + countdownSeconds * 1000,
    remainingSeconds: countdownSeconds,
  }
}

/**
 * Wall-clock countdown timer hook.
 *
 * Uses a deadline (absolute timestamp) rather than interval counting so that
 * background tabs don't accumulate frozen time. Optional pause/resume shifts
 * the deadline when resuming.
 */
export function useCountdownTimer({
  countdownSeconds,
  deadlineAt,
  onExpire,
  resetKey,
}: {
  countdownSeconds: number
  /** Server-provided absolute deadline. Takes priority over a local countdown. */
  deadlineAt?: string | null
  onExpire?: () => void
  resetKey?: string
}) {
  const hasCountdown = countdownSeconds > 0
  const initialDeadline = resolveDeadline(deadlineAt, countdownSeconds)

  const [timeRemaining, setTimeRemaining] = useState(initialDeadline.remainingSeconds)
  const [isPaused, setIsPaused] = useState(false)

  const deadlineRef = useRef(initialDeadline.deadlineMs)
  const pausedAtRef = useRef<number | null>(null) // timestamp when paused, null if running
  const intervalRef = useRef<ReturnType<typeof setInterval> | null>(null)
  const expiredRef = useRef(false) // prevent firing onExpire multiple times
  const onExpireRef = useRef(onExpire)
  onExpireRef.current = onExpire

  // Reset state when countdownSeconds changes (e.g., new round)
  useEffect(() => {
    const resolved = resolveDeadline(deadlineAt, countdownSeconds)
    deadlineRef.current = resolved.deadlineMs
    pausedAtRef.current = null
    expiredRef.current = false
    setTimeRemaining(resolved.remainingSeconds)
    setIsPaused(false)
    if (intervalRef.current) {
      clearInterval(intervalRef.current)
      intervalRef.current = null
    }
  }, [countdownSeconds, deadlineAt, resetKey])

  // Handle pause/resume: shift deadline when pausing/resuming
  useEffect(() => {
    if (!hasCountdown) return
    if (isPaused) {
      pausedAtRef.current = Date.now()
    } else if (pausedAtRef.current !== null) {
      // Resuming: shift deadline forward by the time spent paused
      const pausedDuration = Date.now() - pausedAtRef.current
      deadlineRef.current += pausedDuration
      pausedAtRef.current = null
    }
  }, [isPaused, hasCountdown])

  // Countdown timer — uses wall-clock diff so background tabs catch up correctly
  useEffect(() => {
    if (!hasCountdown) return

    intervalRef.current = setInterval(() => {
      if (pausedAtRef.current !== null) return // paused, don't update
      const remaining = Math.max(0, Math.ceil((deadlineRef.current - Date.now()) / 1000))
      setTimeRemaining(remaining)
      if (remaining <= 0) {
        if (intervalRef.current) clearInterval(intervalRef.current)
      }
    }, 500)

    return () => {
      if (intervalRef.current) clearInterval(intervalRef.current)
    }
  }, [hasCountdown, countdownSeconds, deadlineAt, resetKey])

  // Auto-proceed when timer reaches 0
  useEffect(() => {
    if (hasCountdown && timeRemaining === 0 && !expiredRef.current) {
      expiredRef.current = true
      onExpireRef.current?.()
    }
  }, [hasCountdown, timeRemaining])

  const pause = () => setIsPaused(true)
  const resume = () => setIsPaused(false)

  return { timeRemaining, isPaused, pause, resume, hasCountdown }
}
