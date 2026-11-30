import { useRef, useState } from 'react'
import { apiFetch, generateId } from '../hooks/api/client'
import { useAppStore } from '../stores/appStore'
import type { EscalationRequest, Session } from '../stores/domain'
import { escalationRequiresExplicitUser, openEscalation } from '../utils/escalations'

function target(session: Session | null, gate?: string, displayedRow?: EscalationRequest, now = Date.now()) {
  if (!session || !session.status.startsWith('waiting_') || session.planFormat === 'structured') return null
  const row = openEscalation(session)
  const protocol = session.gateProtocol
  const sameNative = Boolean(protocol?.gate && (!row
    || (row.gate === protocol.gate && row.gateInstanceId === protocol.instanceId)))
  if (displayedRow && (row?.id !== displayedRow.id || row.questionRevision !== displayedRow.questionRevision)) return null
  if (gate && !(gate === 'plan' ? protocol?.gate?.startsWith('plan_') : gate === protocol?.gate)) return null
  if (gate && row && !sameNative) return null
  if (row) {
    if (escalationRequiresExplicitUser(row) || row.reasons?.some(reason => reason.requiresHuman)) return null
    const ready = row.context === 'batch_review' ? session.batchReviewPublic?.ready && session.batchReviewPublic.escalationId === row.id
      : row.context === 'mid_batch' ? session.midBatchPublic?.ready && session.midBatchPublic.escalationId === row.id
      : ['run_budget', 'integration_conclusion_readiness'].includes(row.subcontext || '') ? row.publicationReady
      : sameNative && protocol?.ready
    if (!ready) return null
  } else if (!sameNative || !protocol?.presentationReady || protocol.mode !== 'legacy' || !protocol.presentationRevision) {
    return null
  }
  if (sameNative && (protocol?.reasons?.some(reason => reason.requiresHuman) || protocol?.paused || protocol?.hardWait || protocol?.requiresExplicitUser || protocol?.answerState)) return null
  const deadline = row ? row.deadlineAt : protocol?.deadlineAt
  if (!deadline || !(Date.parse(deadline) > now)) return null
  const body = {
    observed_deadline: deadline,
    ...(row ? { escalation_id: row.id, question_revision: row.questionRevision } : {}),
    gate_instance_id: row ? row.gateInstanceId : protocol?.instanceId,
    ...(sameNative ? { gate: protocol?.gate, presentation_revision: protocol?.presentationRevision } : {}),
  }
  return { key: JSON.stringify([session.id, session.restoreBranchId, body, deadline]), body, deadline }
}

export function ExtendDeadlineButton({ gate, row, language }: {
  gate?: string, row?: EscalationRequest, language: 'en' | 'zh'
}) {
  const session = useAppStore(state => state.currentSession)
  const shown = target(session, gate, row)
  const click = useRef<{ key: string, id: string } | null>(null)
  const pending = useRef(false)
  const [sending, setSending] = useState(false)
  const [error, setError] = useState<{ key: string, message: string } | null>(null)
  if (!session || !shown) return null
  const extend = async () => {
    const current = () => target(useAppStore.getState().currentSession, gate, row)
    if (pending.current || current()?.key !== shown.key) return
    if (click.current?.key !== shown.key) {
      let id = generateId()
      try {
        const saved = JSON.parse(sessionStorage.getItem('scai-deadline-click') ?? 'null')
        if (saved?.key === shown.key && typeof saved.id === 'string') id = saved.id
        sessionStorage.setItem('scai-deadline-click', JSON.stringify({ key: shown.key, id }))
      } catch { /* In-memory retries remain available without browser storage. */ }
      click.current = { key: shown.key, id }
    }
    pending.current = true
    setSending(true)
    setError(null)
    try {
      const result = await apiFetch<{ success: boolean, data: { deadline_at: string } }>(
        `/session/${session.id}/deadline/extend`, {
          method: 'POST', body: JSON.stringify({ ...shown.body, client_request_id: click.current.id }),
        },
      )
      const latest = useAppStore.getState().currentSession
      if (!latest || target(latest, gate, row, 0)?.key !== shown.key) return
      const deadlineAt = result.data.deadline_at
      const updates: Partial<Session> = {}
      if ('escalation_id' in shown.body) {
        updates.escalations = latest.escalations?.map(item => item.id === shown.body.escalation_id ? { ...item, deadlineAt } : item)
      }
      if (shown.body.gate && latest.gateProtocol?.instanceId === shown.body.gate_instance_id && latest.gateProtocol?.deadlineAt) {
        updates.gateProtocol = { ...latest.gateProtocol, deadlineAt }
      }
      useAppStore.getState().updateSession(updates)
      click.current = null
    } catch (cause) {
      setError({ key: shown.key, message: cause instanceof Error ? cause.message : String(cause) })
    } finally {
      pending.current = false
      setSending(false)
    }
  }
  return <div>
    <button type="button" disabled={sending} onClick={() => void extend()}
      className="rounded border border-amber-500 px-3 py-1 text-sm font-medium disabled:opacity-50">
      {language === 'zh' ? '延长截止时间' : 'Extend deadline'}
    </button>
    {error?.key === shown.key && <span role="alert" className="ml-2 text-sm text-red-700">{error.message}</span>}
  </div>
}
