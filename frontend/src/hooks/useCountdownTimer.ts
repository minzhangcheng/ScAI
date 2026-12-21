import { useState, useEffect, useRef } from 'react'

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
  const serverDeadlineMs = deadlineAt ? Date.parse(deadlineAt) : Number.NaN
  const hasServerDeadline = Number.isFinite(serverDeadlineMs)
  const remainingFromDeadline = () => {
    if (!hasServerDeadline) return countdownSeconds
    return Math.max(0, Math.ceil((serverDeadlineMs - Date.now()) / 1000))
  }

  const [timeRemaining, setTimeRemaining] = useState(
    hasCountdown ? remainingFromDeadline() : 0,
  )
  const [isPaused, setIsPaused] = useState(false)

  const deadlineRef = useRef(
    hasCountdown
      ? hasServerDeadline ? serverDeadlineMs : Date.now() + countdownSeconds * 1000
      : 0,
  )
  const pausedAtRef = useRef<number | null>(null) // timestamp when paused, null if running
  const intervalRef = useRef<ReturnType<typeof setInterval> | null>(null)
  const expiredRef = useRef(false) // prevent firing onExpire multiple times
  const onExpireRef = useRef(onExpire)
  onExpireRef.current = onExpire

  // Reset state when countdownSeconds changes (e.g., new round)
  useEffect(() => {
    const active = countdownSeconds > 0
    const parsed = deadlineAt ? Date.parse(deadlineAt) : Number.NaN
    const serverDeadline = Number.isFinite(parsed) ? parsed : Number.NaN
    deadlineRef.current = active
      ? Number.isFinite(serverDeadline)
        ? serverDeadline
        : Date.now() + countdownSeconds * 1000
      : 0
    pausedAtRef.current = null
    expiredRef.current = false
    setTimeRemaining(active
      ? Number.isFinite(serverDeadline)
        ? Math.max(0, Math.ceil((serverDeadline - Date.now()) / 1000))
        : countdownSeconds
      : 0)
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
