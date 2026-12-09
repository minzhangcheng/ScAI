import { useState } from 'react'
import { ChevronDown } from 'lucide-react'

import {
  getRestoreStatus,
  restoreSnapshot,
} from '../../hooks/api/snapshots'
import type {
  BatchReviewSummary, GateDecisionRecord, UnifiedReviewHistoryEntry,
} from '../../stores/domain'
import { actionSummary, gateLabel } from '../../utils/escalations'

interface Props {
  sessionId: string
  records: GateDecisionRecord[]
  batchReviews?: BatchReviewSummary[]
  unifiedHistory?: UnifiedReviewHistoryEntry[]
  language?: 'en' | 'zh'
  onOpenSession?: (sessionId: string) => void
}

const ACTOR_LABEL: Record<string, string> = {
  user: 'You (PI)',
  co_pi: 'Co-PI',
  timer: 'Timer',
}

export function DecisionLogPanel({
  sessionId, records, batchReviews = [], unifiedHistory = [],
  language = 'en', onOpenSession,
}: Props) {
  const [busy, setBusy] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)
  const restore = async (record: GateDecisionRecord) => {
    if (!record.snapshotId || busy) return
    setBusy(record.id)
    setError(null)
    try {
      const { job_id: jobId } = await restoreSnapshot(sessionId, record.snapshotId)
      for (;;) {
        const status = await getRestoreStatus(jobId)
        if (status.status === 'completed' && status.new_session_id) {
          onOpenSession?.(status.new_session_id)
          return
        }
        if (status.status === 'failed') {
          setError(status.error || 'restore failed')
          return
        }
        await new Promise(resolve => setTimeout(resolve, 1500))
      }
    } catch (err) {
      setError(String(err))
    } finally {
      setBusy(null)
    }
  }
  if (!records.length && !batchReviews.length && !unifiedHistory.length) return null
  return (
    <details
      key={sessionId}
      className="group rounded-xl border border-gray-200 bg-white text-sm dark:border-gray-700 dark:bg-surface-900"
    >
      <summary className="flex cursor-pointer list-none items-center justify-between gap-2 px-3 py-2 font-medium text-gray-900 dark:text-gray-100 [&::-webkit-details-marker]:hidden">
        {language === 'zh' ? '决策记录' : 'Decision log'}
        <ChevronDown aria-hidden="true" className="h-4 w-4 shrink-0 text-gray-500 group-open:rotate-180" />
      </summary>
      <div className="max-h-64 overflow-y-auto px-3 pb-3">
        {error && <div className="mb-2 text-xs text-red-600">{error}</div>}
        <div className="space-y-2">
          {[...records].reverse().map(record => (
            <div key={record.id} className="rounded-lg border border-gray-100 p-2 dark:border-gray-800">
              <div className="flex flex-wrap items-center gap-2">
                <span className="font-medium text-gray-800 dark:text-gray-100">
                  {gateLabel(record.gate)}
                </span>
                <span className="text-xs text-gray-500">
                  {ACTOR_LABEL[record.actor] || record.actor}
                </span>
                <span className="text-xs text-gray-500">
                  r{record.roundNumber}{record.stage ? `/${record.stage}` : ''}
                </span>
                <span className="text-xs text-gray-500">
                  {record.mode}{record.mandateVersion ? ` v${record.mandateVersion}` : ''}
                </span>
                <span className="ml-auto text-xs text-gray-400">{record.createdAt}</span>
              </div>
              <div className="text-gray-700 dark:text-gray-200">
                {actionSummary(record.action)}
              </div>
              {record.rationale && (
                <div className="text-xs text-gray-500">{record.rationale}</div>
              )}
              {record.snapshotId && (
                <button
                  className="mt-1 text-xs text-accent-600 hover:underline"
                  onClick={() => void restore(record)}
                  disabled={busy === record.id}
                >
                  {language === 'zh' ? '恢复到此决策之前' : 'Restore before this decision'}
                </button>
              )}
            </div>
          ))}
        </div>
        {!!unifiedHistory.length && (
          <div className="mt-3 border-t border-gray-200 pt-2 dark:border-gray-700">
            <div className="mb-1 text-xs font-medium text-gray-700 dark:text-gray-300">
              {language === 'zh' ? '批次评审' : 'Batch reviews'}
            </div>
            <div className="space-y-1">
              {[...unifiedHistory].reverse().map(review => (
                <div key={review.id} className="rounded border border-gray-100 p-2 text-xs dark:border-gray-800">
                  <div className="flex flex-wrap items-center gap-2 text-gray-500">
                    <span className="font-medium text-gray-700 dark:text-gray-200">
                      {review.controlAction || review.reviewStatus}
                    </span>
                    <span>{review.actor}</span>
                    <span>r{review.roundNumber}</span>
                    {review.superseded && <span>superseded</span>}
                  </div>
                  {review.reasoning && (
                    <div className="mt-1 text-gray-600 dark:text-gray-300">{review.reasoning}</div>
                  )}
                  {review.requestedChanges && (
                    <div className="mt-1 text-amber-700 dark:text-amber-300">
                      {review.requestedChanges}
                    </div>
                  )}
                </div>
              ))}
            </div>
          </div>
        )}
        {!!batchReviews.length && !unifiedHistory.length && (
          <div className="mt-3 border-t border-gray-200 pt-2 text-xs dark:border-gray-700">
            {batchReviews.slice(-4).map(review => (
              <div key={review.id} className="flex flex-wrap gap-2 text-gray-500">
                <span className="font-medium text-gray-700 dark:text-gray-200">
                  {review.controlAction}
                </span>
                <span>{review.actor}</span>
                <span>r{review.roundNumber}</span>
              </div>
            ))}
          </div>
        )}
      </div>
    </details>
  )
}
