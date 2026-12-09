import { useEffect, useRef, useState } from 'react'
import { AlertCircle, CheckCircle2, Loader2, Pause } from 'lucide-react'
import { MarkdownContent } from '../MarkdownContent'
import { apiFetch } from '../../hooks/api/client'
import type {
  BatchSummary, CohortDeclarationSummary,
} from '../../stores/domain'

import { RoundSummaries } from '../analysis/RoundSummaries'
import type { AnalysisPanelController } from './useAnalysisPanelController'

function normalizeDeclaration(
  value: unknown,
): CohortDeclarationSummary | null {
  if (!value || typeof value !== 'object') return null
  const record = value as Record<string, unknown>
  return {
    id: String(record.id ?? ''),
    planId: String(record.plan_id ?? ''),
    planVersion: String(record.plan_version ?? ''),
    scope: record.scope === 'subset' ? 'subset' : 'full',
    excludedSamples: Array.isArray(record.excluded_samples)
      ? record.excluded_samples.map(String) : [],
    excludedGroups: Array.isArray(record.excluded_groups)
      ? record.excluded_groups.map(String) : [],
    regrouping: (record.regrouping as string | null | undefined) ?? null,
    subsetRule: (record.subset_rule as string | null | undefined) ?? null,
    mandateVersion: (record.mandate_version as number | null | undefined) ?? null,
    acceptedBy: (record.accepted_by as string | null | undefined) ?? null,
    createdAt: (record.created_at as string | undefined) ?? undefined,
  }
}

function normalizeHistoricalBatch(value: Record<string, unknown>): BatchSummary {
  return {
    dispatchId: String(value.dispatch_id ?? ''),
    roundNumber: Number(value.round_number ?? 0),
    budgetScope: String(value.budget_scope ?? ''),
    stage: String(value.stage ?? ''),
    planId: String(value.plan_id ?? ''),
    planVersion: String(value.plan_version ?? ''),
    kind: String(value.kind ?? ''),
    origin: String(value.origin ?? ''),
    state: String(value.state ?? ''),
    resultStatus: (value.result_status as string | null | undefined) ?? null,
    reviewStatus: String(value.review_status ?? ''),
    reviewAction: (value.review_action as string | null | undefined) ?? null,
    reviewActor: (value.review_actor as string | null | undefined) ?? null,
    reviewContinuation: (value.review_continuation as string | null | undefined) ?? null,
    reviewReasoning: String(value.review_reasoning ?? ''),
    declaration: normalizeDeclaration(value.declaration),
    additionalExecutionCyclesUsed: Number(value.additional_execution_cycles_used ?? 0),
    additionalExecutionCyclesLimit: Number(value.additional_execution_cycles_limit ?? 0),
    lineageId: String(value.lineage_id ?? 'main'),
  }
}

interface AnalysisStatusViewProps {
  controller: AnalysisPanelController
}

export function AnalysisStatusView({ controller }: AnalysisStatusViewProps) {
  const {
    agents, answerReceived, answerResumeFailed,
    answerResumePending, currentSession, expandedRound, getAgentStatus, language,
    retryAnswerResume, withdrawGateAnswer, roundSummaries, setExpandedRound, t, unresolvedErrors,
  } = controller
  const [historyRound, setHistoryRound] = useState<number | null>(null)
  const [historyRoundInput, setHistoryRoundInput] = useState(1)
  const [historyBatches, setHistoryBatches] = useState<BatchSummary[]>([])
  const [historyLoading, setHistoryLoading] = useState(false)
  const [historyError, setHistoryError] = useState<string | null>(null)
  const [viewedPlan, setViewedPlan] = useState<{
    id: string; body: string; stage: string; status: string
  } | null>(null)
  const [planLoading, setPlanLoading] = useState<string | null>(null)
  const requestSeq = useRef(0)
  const planRequestSeq = useRef(0)
  const maxHistoryRound = Math.max(
    1, Number(currentSession?.currentRound || 1) - 1,
  )
  useEffect(() => {
    // A session/branch/round change invalidates any in-flight or displayed
    // historical response.  The sequence bump makes a late response a no-op.
    requestSeq.current += 1
    planRequestSeq.current += 1
    setHistoryRound(null)
    setHistoryRoundInput(Math.max(1, Number(currentSession?.currentRound || 1) - 1))
    setHistoryBatches([])
    setHistoryError(null)
    setHistoryLoading(false)
    setViewedPlan(null)
    setPlanLoading(null)
    return () => {
      requestSeq.current += 1
      planRequestSeq.current += 1
    }
  }, [currentSession?.id, currentSession?.currentRound, currentSession?.restoreBranchId])
  if (!currentSession) return null
  const isRunning = currentSession.status === 'running'
  const loadBatchesForRound = async (target: number) => {
    const seq = ++requestSeq.current
    const sessionId = currentSession.id
    setHistoryLoading(true)
    setHistoryError(null)
    try {
      const payload = await apiFetch<{ batches: Record<string, unknown>[] }>(
        `/session/${sessionId}/batches?round=${target}`,
      )
      if (seq !== requestSeq.current) return
      setHistoryRound(target)
      setHistoryBatches((payload.batches || []).map(normalizeHistoricalBatch))
    } catch (error) {
      if (seq !== requestSeq.current) return
      setHistoryError(String(error))
    } finally {
      if (seq === requestSeq.current) setHistoryLoading(false)
    }
  }
  const loadPreviousBatches = async () => {
    const target = Math.min(
      maxHistoryRound,
      Math.max(1, Number(historyRoundInput || maxHistoryRound)),
    )
    await loadBatchesForRound(target)
  }
  const closeViewedPlan = () => {
    planRequestSeq.current += 1
    setPlanLoading(null)
    setViewedPlan(null)
  }
  const togglePlanVersion = async (versionId: string) => {
    if (viewedPlan?.id === versionId) {
      closeViewedPlan()
      return
    }
    const seq = ++planRequestSeq.current
    setPlanLoading(versionId)
    try {
      const payload = await apiFetch<{
        id: string; body: string; stage: string; status: string
      }>(`/session/${currentSession.id}/plans/${versionId}`)
      if (seq === planRequestSeq.current) setViewedPlan(payload)
    } catch (error) {
      if (seq !== planRequestSeq.current) return
      setViewedPlan({
        id: versionId,
        body: String(error),
        stage: '',
        status: 'unavailable',
      })
    } finally {
      if (seq === planRequestSeq.current) setPlanLoading(null)
    }
  }

  return (
    <>
      {/* Agent Status - Compact Row */}
      <div className="py-3 border-b border-slate-200 dark:border-slate-700">
        <div className="flex items-center gap-2 flex-wrap">
          {agents.map((agent) => {
            const status = getAgentStatus(agent.id)
            const Icon = agent.icon

            return (
              <div
                key={agent.id}
                className={`flex items-center gap-2 px-3 py-1.5 rounded-full text-sm whitespace-nowrap ${
                  status === 'working'
                    ? 'bg-blue-100 dark:bg-blue-900/60 text-blue-700 dark:text-blue-300'
                    : status === 'done'
                    ? 'bg-green-100 dark:bg-green-900/60 text-green-700 dark:text-green-300'
                    : status === 'error'
                    ? 'bg-red-100 dark:bg-red-900/60 text-red-700 dark:text-red-300'
                    : 'bg-slate-100 dark:bg-slate-800 text-slate-600 dark:text-slate-300'
                }`}
              >
                {status === 'working' ? (
                  currentSession.status === 'paused' ? (
                    <Pause className="w-3.5 h-3.5" />
                  ) : (
                    <Loader2 className="w-3.5 h-3.5 animate-spin" />
                  )
                ) : (
                  <Icon className="w-3.5 h-3.5" />
                )}
                <span>{agent.name}</span>
              </div>
            )
          })}
        </div>
      </div>

      {/* Agent Errors Display */}
      {(() => {
        if (unresolvedErrors.length === 0) return null

        return (
          <div className="py-3 border-b border-slate-200 dark:border-slate-700">
            <div className="flex items-center gap-2 mb-2">
              <AlertCircle className="w-4 h-4 text-red-500 dark:text-red-400" />
              <span className="text-sm font-medium text-red-700 dark:text-red-300">
                {language === 'zh' ? '分析错误' : 'Analysis Errors'} ({unresolvedErrors.length})
              </span>
            </div>
            <div className="space-y-2">
              {unresolvedErrors.map((error) => {
                const agentInfo = agents.find(a => a.id === error.agent)
                return (
                  <div
                    key={error.id}
                    className="flex items-start gap-2 p-2 bg-red-50 dark:bg-red-950/40 border border-red-200 dark:border-red-800 rounded-lg text-sm"
                  >
                    <div className="flex-1">
                      <div className="flex items-center gap-2 flex-wrap">
                        <span className={`px-2 py-0.5 rounded text-xs font-medium ${
                          error.agent === 'pathology' ? 'bg-rose-100 dark:bg-rose-900/60 text-rose-700 dark:text-rose-300' :
                          error.agent === 'bioinformatics' ? 'bg-emerald-100 dark:bg-emerald-900/60 text-emerald-700 dark:text-emerald-300' :
                          error.agent === 'biochemistry' ? 'bg-amber-100 dark:bg-amber-900/60 text-amber-700 dark:text-amber-300' :
                          error.agent === 'literature' ? 'bg-blue-100 dark:bg-blue-900/60 text-blue-700 dark:text-blue-300' :
                          'bg-slate-100 dark:bg-slate-800 text-slate-700 dark:text-slate-300'
                        }`}>
                          {agentInfo?.name || error.agent}
                        </span>
                        <span className="text-xs text-slate-500 dark:text-slate-400">Round {error.round}</span>
                        <span className="text-xs text-slate-400 dark:text-slate-500">{error.errorType}</span>
                      </div>
                      <p className="text-red-700 dark:text-red-300 mt-1">{error.message}</p>
                      {error.details && (
                        <details className="mt-1">
                          <summary className="text-xs text-red-500 dark:text-red-400 cursor-pointer hover:text-red-700 dark:hover:text-red-300">
                            {language === 'zh' ? '查看详情' : 'View Details'}
                          </summary>
                          <pre className="text-xs text-red-600 dark:text-red-300 mt-1 whitespace-pre-wrap bg-red-100 dark:bg-red-950/40 p-2 rounded max-h-32 overflow-y-auto">
                            {error.details}
                          </pre>
                        </details>
                      )}
                    </div>
                  </div>
                )
              })}
            </div>
          </div>
        )
      })()}

      {/* Main Content Area - Scrollable */}
      <div className="flex-1 overflow-y-auto py-4 space-y-4">
        {currentSession.planReadOnly && (
          <div
            role="status"
            className="rounded-lg border border-amber-300 bg-amber-50 px-4 py-3 text-sm text-amber-900 dark:border-amber-700 dark:bg-amber-950/40 dark:text-amber-200"
          >
            {t('readOnlyLegacySession')}
          </div>
        )}
        {(answerReceived || currentSession.gateProtocol?.supplementaryRequestId && currentSession.gateProtocol.resumeRequired) && (
          <div
            role="status"
            className="flex flex-wrap items-center gap-3 rounded-lg border border-blue-300 bg-blue-50 px-4 py-3 text-sm text-blue-900 dark:border-blue-700 dark:bg-blue-950/40 dark:text-blue-200"
          >
            <span>{t(currentSession.gateProtocol?.supplementaryRequestId ? 'gateSupplementResume' : 'gateAnswerReceived')}</span>
            {answerResumeFailed && (
              <span className="text-amber-800 dark:text-amber-200">
                {t('gateAnswerResumeFailed')}
              </span>
            )}
            {!currentSession.gateProtocol?.supplementaryRequestId && (currentSession.status === 'waiting_plan_review' || currentSession.gateProtocol?.gate === 'round_acceptance') && (
              <button type="button" onClick={withdrawGateAnswer}>{t('planReviewWithdrawAnswer')}</button>
            )}
            {(answerResumeFailed || currentSession.gateProtocol?.resumeRequired) && !answerResumePending && (
              <button
                type="button"
                onClick={retryAnswerResume}
                className="rounded-md border border-blue-400 px-3 py-1 text-xs font-medium text-blue-800 hover:bg-blue-100 dark:border-blue-500 dark:text-blue-100 dark:hover:bg-blue-900/40"
              >
                {t('gateAnswerResumeManual')}
              </button>
            )}
          </div>
        )}
        <RoundSummaries
          roundSummaries={roundSummaries}
          currentSession={currentSession}
          expandedRound={expandedRound}
          setExpandedRound={setExpandedRound}
          isRunning={isRunning}
          language={language}
        />

        {currentSession.currentPlan && (
          <div className="rounded-xl border border-slate-200 dark:border-slate-700 p-4">
            <h3 className="mb-2 text-sm font-semibold text-slate-900 dark:text-slate-100">
              {t('batchCurrentPlan')}
            </h3>
            <div className="mb-2 flex flex-wrap items-center gap-2 text-xs text-slate-500">
              <span className="font-mono">{currentSession.currentPlan.id.slice(0, 10)}</span>
              <span>{currentSession.currentPlan.stage}</span>
              <span>{currentSession.currentPlan.status}</span>
              {currentSession.currentPlan.approvedBy && (
                <span>· {currentSession.currentPlan.approvedBy}</span>
              )}
            </div>
            {currentSession.currentPlan.changeExplanation && (
              <p className="mb-2 text-xs text-amber-700 dark:text-amber-300">
                {currentSession.currentPlan.changeExplanation}
              </p>
            )}
            {currentSession.currentPlan.body && (
              <div className="text-sm text-slate-700 dark:text-slate-200">
                <MarkdownContent content={currentSession.currentPlan.body} />
              </div>
            )}
          </div>
        )}

        {!!(currentSession.planVersions?.length) && (
          <div className="rounded-xl border border-slate-200 dark:border-slate-700 p-4">
            <h3 className="mb-2 text-sm font-semibold text-slate-900 dark:text-slate-100">
              {t('batchPlanVersion')}
            </h3>
            <div className="space-y-1">
              {(currentSession.planVersions || []).map((version) => (
                <div key={version.id} className="flex flex-wrap items-center gap-2 text-xs">
                  <span className="font-mono text-slate-500">{version.id.slice(0, 10)}</span>
                  <span className="rounded bg-slate-100 px-1.5 py-0.5 dark:bg-slate-800">
                    {version.stage}
                  </span>
                  <span className="text-slate-500">{version.status}</span>
                  {version.approvedBy && <span className="text-slate-500">· {version.approvedBy}</span>}
                  {version.changeExplanation && (
                    <span className="truncate text-slate-500">· {version.changeExplanation}</span>
                  )}
                  <button
                    className="text-accent-600 hover:underline"
                    onClick={() => void togglePlanVersion(version.id)}
                    disabled={planLoading === version.id}
                    aria-expanded={viewedPlan?.id === version.id}
                  >
                    {planLoading === version.id ? '...' : viewedPlan?.id === version.id
                      ? (language === 'zh' ? '收起' : 'Collapse')
                      : (language === 'zh' ? '查看' : 'View')}
                  </button>
                </div>
              ))}
            </div>
            {viewedPlan && (
              <div className="mt-3 rounded-lg border border-slate-200 p-3 dark:border-slate-700">
                <div className="mb-2 flex items-center justify-between text-xs text-slate-500">
                  <span>
                    {viewedPlan.id.slice(0, 10)}
                    {viewedPlan.stage ? ` · ${viewedPlan.stage}` : ''}
                    {viewedPlan.status ? ` · ${viewedPlan.status}` : ''}
                  </span>
                  <button
                    aria-label={language === 'zh' ? '关闭计划详情' : 'Close plan details'}
                    onClick={closeViewedPlan}
                  >
                    ×
                  </button>
                </div>
                {viewedPlan.body ? (
                  <div className="max-h-80 overflow-auto text-sm">
                    <MarkdownContent content={viewedPlan.body} />
                  </div>
                ) : (
                  <p className="text-xs text-slate-500">
                    {t('batchPlanBodyUnavailable')}
                  </p>
                )}
              </div>
            )}
          </div>
        )}

        {!!(currentSession.batchSummaries?.length || currentSession.currentRound > 1) && (
          <div className="rounded-xl border border-slate-200 dark:border-slate-700 p-4">
            {currentSession.roundLoopPublic?.wallClockExhausted && (
              <div className="mb-3 rounded-lg border border-amber-300 bg-amber-50 px-3 py-2 text-xs text-amber-800">
                {t('wallClockBudgetExhaustedNote')}
              </div>
            )}
            <div className="flex items-center justify-between mb-3">
              <h3 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
                {t('batchViewTitle')}
              </h3>
              {currentSession.roundLoopPublic?.additionalExecutionCyclesUsed != null && (
                <span className="text-xs text-slate-500">
                  {t('batchCycles')}
                  {': '}
                  {currentSession.roundLoopPublic.additionalExecutionCyclesUsed}
                  {' / '}
                  {currentSession.roundLoopPublic.additionalExecutionCyclesLimit ?? 0}
                  {' '}
                  <span className="text-slate-400">({t('batchCyclesSharedHint')})</span>
                </span>
              )}
              {currentSession.currentRound > 1 && (
                <div className="flex items-center gap-1">
                  <input
                    aria-label={t('batchHistoryRound')}
                    className="w-14 rounded border border-slate-300 bg-transparent px-1 py-0.5 text-xs dark:border-slate-600"
                    type="number"
                    min={1}
                    max={maxHistoryRound}
                    value={historyRoundInput}
                    onChange={(event) => setHistoryRoundInput(
                      Number(event.target.value) || 1,
                    )}
                  />
                  <button
                    className="text-xs text-accent-600 hover:underline"
                    onClick={() => void loadPreviousBatches()}
                    disabled={historyLoading}
                  >
                    {historyLoading ? '...' : t('batchLoadHistory')}
                  </button>
                </div>
              )}
            </div>
            <div className="space-y-2">
              {(currentSession.batchSummaries || []).map((batch) => (
                <div
                  key={batch.dispatchId}
                  className="rounded-lg border border-slate-200 dark:border-slate-700 px-3 py-2 text-sm"
                >
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="font-medium text-slate-800 dark:text-slate-200">
                      R{batch.roundNumber} · {batch.stage || 'full'}
                    </span>
                    <span className="text-xs text-slate-500">
                      {t('batchPlanVersion')}: {batch.planVersion || batch.planId}
                    </span>
                    <span className="text-xs text-slate-500">
                      {batch.resultStatus || batch.state}
                    </span>
                    {batch.reviewAction && (
                      <span className="rounded bg-slate-100 dark:bg-slate-800 px-2 py-0.5 text-xs">
                        {batch.reviewAction}{batch.reviewActor ? ` · ${batch.reviewActor}` : ''}
                      </span>
                    )}
                  </div>
                  {batch.declaration && (
                    <p className="mt-1 text-xs text-slate-500">
                      {t('batchCohortDeclaration')}: {batch.declaration.scope}
                      {batch.declaration.regrouping ? ` — ${batch.declaration.regrouping}` : ''}
                    </p>
                  )}
                  {batch.reviewReasoning && (
                    <p className="mt-1 text-xs text-slate-600 dark:text-slate-300">
                      <span className="font-medium">{t('batchReviewReasoning')}: </span>
                      {batch.reviewReasoning}
                    </p>
                  )}
                  {batch.reviewContinuation && (
                    <p className="mt-1 text-xs text-slate-500">
                      {t('batchReviewContinuation')}: {batch.reviewContinuation}
                    </p>
                  )}
                  <p className="mt-1 text-xs text-slate-500">
                    {t('batchCycles')}: {batch.additionalExecutionCyclesUsed}
                    {' / '}
                    {batch.additionalExecutionCyclesLimit}
                    {' · '}lineage: {batch.lineageId}
                  </p>
                </div>
              ))}
            </div>
            {historyRound != null && (
              <div className="mt-4 border-t border-slate-200 pt-3 dark:border-slate-700">
                <h4 className="mb-2 text-xs font-semibold text-slate-700 dark:text-slate-300">
                  {t('batchHistoryTitle')} · R{historyRound}
                </h4>
                <div className="space-y-2">
                  {historyBatches.map((batch) => (
                    <div
                      key={batch.dispatchId}
                      className="rounded-lg border border-slate-200 px-3 py-2 text-xs dark:border-slate-700"
                    >
                      <div className="flex flex-wrap items-center gap-2">
                        <span className="font-medium text-slate-700 dark:text-slate-200">
                          {batch.stage || 'full'} · {batch.state}
                        </span>
                        <span className="text-slate-500">{batch.reviewStatus}</span>
                        {batch.reviewAction && (
                          <span className="rounded bg-slate-100 px-2 py-0.5 dark:bg-slate-800">
                            {batch.reviewAction}
                          </span>
                        )}
                      </div>
                      {batch.declaration && (
                        <p className="mt-1 text-slate-500">
                          {t('batchCohortDeclaration')}: {batch.declaration.scope}
                          {batch.declaration.excludedSamples.length > 0
                            ? ` · excluded samples: ${batch.declaration.excludedSamples.join(', ')}`
                            : ''}
                          {batch.declaration.excludedGroups.length > 0
                            ? ` · excluded groups: ${batch.declaration.excludedGroups.join(', ')}`
                            : ''}
                          {batch.declaration.regrouping
                            ? ` — ${batch.declaration.regrouping}` : ''}
                        </p>
                      )}
                      {batch.reviewReasoning && (
                        <p className="mt-1 text-slate-600 dark:text-slate-300">
                          {batch.reviewReasoning}
                        </p>
                      )}
                    </div>
                  ))}
                </div>
                {historyError && (
                  <p className="mt-2 text-xs text-red-600">{historyError}</p>
                )}
              </div>
            )}
          </div>
        )}

        {/* Brief Analysis Result */}
        {currentSession.finalSummary && (
          <div className="bg-gradient-to-br from-accent-50 dark:from-accent-950/40 to-accent-100 dark:to-accent-900/40 border border-accent-200 dark:border-accent-800 rounded-2xl p-6">
            <div className="flex items-center gap-3 mb-4">
              <div className="p-2 bg-accent-100 dark:bg-accent-900/60 rounded-lg">
                <CheckCircle2 className="w-5 h-5 text-accent-600 dark:text-accent-400" />
              </div>
              <h3 className="font-display font-semibold text-accent-900 dark:text-accent-200">{t('finalReport')}</h3>
            </div>
            <div className="text-slate-700 dark:text-slate-200">
              <MarkdownContent content={currentSession.finalSummary} />
            </div>
          </div>
        )}
      </div>
    </>
  )
}
