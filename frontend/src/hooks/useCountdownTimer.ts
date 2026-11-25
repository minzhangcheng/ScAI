import { useState, useEffect, useRef } from 'react'

/**
 * Wall-clock countdown timer hook.
 *
 * Uses a deadline (absolute timestamp) rather than interval counting so that
 * background tabs don't accumulate frozen time. Optional pause/resume shifts
 * the deadline when resuming.
 *
 * ``paused`` is a *server-owned* freeze (session Pause / a suspended gate): the
 * remaining value is frozen on screen and the timer can never fire onExpire,
 * because only the server decides that a gate presentation expired. It is
 * deliberately separate from the local pause/resume API.
 */
export function useCountdownTimer({
  countdownSeconds,
  onExpire,
  resetKey,
  paused = false,
}: {
  countdownSeconds: number
  onExpire?: () => void
  resetKey?: string
  /** Freeze the visible remaining time without letting the timer expire. */
  paused?: boolean
}) {
  const hasCountdown = countdownSeconds > 0

  const [timeRemaining, setTimeRemaining] = useState(hasCountdown ? countdownSeconds : 0)
  const [isPaused, setIsPaused] = useState(false)

  const deadlineRef = useRef(hasCountdown ? Date.now() + countdownSeconds * 1000 : 0)
  const pausedAtRef = useRef<number | null>(null) // timestamp when paused, null if running
  const intervalRef = useRef<ReturnType<typeof setInterval> | null>(null)
  const expiredRef = useRef(false) // prevent firing onExpire multiple times
  const onExpireRef = useRef(onExpire)
  onExpireRef.current = onExpire
  const serverPausedRef = useRef(paused)
  serverPausedRef.current = paused
  const timeRemainingRef = useRef(timeRemaining)
  timeRemainingRef.current = timeRemaining

  // Reset state when countdownSeconds changes (e.g., new round)
  useEffect(() => {
    const active = countdownSeconds > 0
    deadlineRef.current = active ? Date.now() + countdownSeconds * 1000 : 0
    pausedAtRef.current = null
    expiredRef.current = false
    setTimeRemaining(active ? countdownSeconds : 0)
    setIsPaused(false)
    if (intervalRef.current) {
      clearInterval(intervalRef.current)
      intervalRef.current = null
    }
  }, [countdownSeconds, resetKey])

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

  // Server-side pause/resume. On resume the displayed remaining value becomes
  // the new local deadline so a countdown restarted by the server (same
  // numeric value) does not jump back to a stale deadline.
  useEffect(() => {
    if (!hasCountdown) return
    if (!paused) {
      deadlineRef.current = Date.now() + timeRemainingRef.current * 1000
      if (timeRemainingRef.current <= 0) expiredRef.current = true
    }
  }, [paused, hasCountdown])

  // Countdown timer — uses wall-clock diff so background tabs catch up correctly
  useEffect(() => {
    if (!hasCountdown) return

    intervalRef.current = setInterval(() => {
      if (pausedAtRef.current !== null) return // paused, don't update
      if (serverPausedRef.current) return // server-paused: freeze the display
      const remaining = Math.max(0, Math.ceil((deadlineRef.current - Date.now()) / 1000))
      setTimeRemaining(previous => (previous === remaining ? previous : remaining))
      if (remaining <= 0) {
        if (intervalRef.current) clearInterval(intervalRef.current)
      }
    }, 500)

    return () => {
      if (intervalRef.current) clearInterval(intervalRef.current)
    }
  }, [hasCountdown, countdownSeconds, resetKey])

  // Auto-proceed when timer reaches 0. A server-side pause freezes the
  // remaining value and must never let the client decide the gate expired.
  useEffect(() => {
    if (paused) return
    if (hasCountdown && timeRemaining === 0 && !expiredRef.current) {
      expiredRef.current = true
      onExpireRef.current?.()
    }
  }, [hasCountdown, timeRemaining, paused])

  const pause = () => setIsPaused(true)
  const resume = () => setIsPaused(false)

  return { timeRemaining, isPaused, pause, resume, hasCountdown }
}
