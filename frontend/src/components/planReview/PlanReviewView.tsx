import {
  AlertTriangle, CheckCircle2, ChevronDown, ChevronUp, Clock, Edit3, FileDown,
} from 'lucide-react'

import type { PlanReviewController } from './usePlanReviewController'
import { EscalationBanner } from '../escalation/EscalationBanner'
import { GateTimingNotice } from '../GateTimingNotice'
import { MarkdownContent } from '../MarkdownContent'
import { countdownSecondsFor } from '../../utils/escalations'

interface PlanReviewViewProps {
  controller: PlanReviewController
}

export function PlanReviewView({ controller }: PlanReviewViewProps) {
  const {
    cohortDeclaration, expandedSteps, handleApprove, handleDownloadDialogue, handleSkip, handleSubmitModify,
    hasCountdown, hardWait, hardWaitConfirmed, phaseLabel, plan, round, setHardWaitConfirmed,
    setShowModifyInput, setUserInput, showModifyInput, stageLabel, submitting, t, timerDisplay,
    timerUrgent, toggleStep, userInput, escalation, actionReadiness,
    contentLoading, timingSource, paused, triggerCode, triggerDetail, sampleConflicts, onRetryAnswer, onWithdrawAnswer, onPause, onResume, onStopSummarize,
    deliverableRows, deliverableError, deliverableRowsDirty, hasDeliverableBaseline,
    updateDeliverableRow, addDeliverableRow, removeDeliverableRow, clearDeliverables,
    resetDeliverables, deliverableKinds, maxDeliverables, canSubmitModify,
  } = controller
  const deliverables = plan?.deliverables ?? []
  const actionsReady = actionReadiness === 'ready' && !paused
  if (!plan) return null
  if (contentLoading) {
    return (
      <div role="dialog" aria-modal="true" aria-label={t('planReviewTitle')} className="fixed inset-0 z-50 flex items-center justify-center bg-black/50">
        <div className="bg-white dark:bg-surface-900 rounded-2xl shadow-modal w-full max-w-4xl mx-4 overflow-hidden">
          <div className="flex items-center justify-between px-6 py-4 border-b border-gray-200 dark:border-gray-700">
            <h2 className="text-lg font-semibold text-gray-900 dark:text-gray-100">
              {t('planReviewTitle')} — {phaseLabel} — Round {round} — {stageLabel}
            </h2>
          </div>
          <div
            role="status"
            className="m-6 rounded-lg border border-slate-300 bg-slate-50 px-4 py-3 text-sm text-slate-700 dark:border-slate-600 dark:bg-slate-800/60 dark:text-slate-200"
          >
            {actionReadiness === 'failed'
              ? t('gatePresentationPrepareFailed')
              : actionReadiness === 'received'
                ? t('gateAnswerReceived')
                : t('gatePresentationPreparing')}
            {' '}
            {t('gatePresentationLoadingContent')}
          </div>
          {timingSource && (
            <div className="mx-6 mt-4">
              <GateTimingNotice gate="plan" timingSource={timingSource} />
            </div>
          )}
          <div className="flex items-center justify-end gap-3 px-6 py-4 border-t border-gray-200 bg-gray-50">
            <button
              type="button"
              disabled
              className="flex items-center gap-1.5 px-4 py-2 text-sm bg-green-600 text-white rounded-lg disabled:opacity-50"
            >
              <CheckCircle2 className="w-4 h-4" />
              {hardWait ? t('planReviewApproveHardWait') : t('planReviewApprove')}
            </button>
          </div>
        </div>
      </div>
    )
  }
  const hasTextBody = Boolean(plan.body && plan.body.trim())
  return (
    <div role="dialog" aria-modal="true" aria-label={t('planReviewTitle')} className="fixed inset-0 z-50 flex items-center justify-center bg-black/50">
      <div className="bg-white dark:bg-surface-900 rounded-2xl shadow-modal w-full max-w-4xl max-h-[90vh] overflow-hidden flex flex-col">
        <div className="flex items-center justify-between px-6 py-4 border-b border-gray-200 dark:border-gray-700">
          <div className="flex items-center gap-3">
            <h2 className="text-lg font-semibold text-gray-900 dark:text-gray-100">
              {t('planReviewTitle')} — {phaseLabel} — Round {round} — {stageLabel}
            </h2>
          </div>
          <div className="flex items-center gap-3">
            {hasCountdown && (
              <>
                <div className="flex items-center gap-2">
                  <Clock className={`w-4 h-4 ${timerUrgent ? 'text-red-500' : 'text-slate-500 dark:text-slate-400'}`} />
                  <span className={`font-mono text-lg tabular-nums ${
                    timerUrgent ? 'text-red-600 animate-pulse' : 'text-slate-700 dark:text-slate-200'
                  }`}>
                    {timerDisplay}
                  </span>
                </div>
              </>
            )}
            {(paused ? onResume : onPause) && (
              <button type="button" onClick={paused ? onResume : onPause} className="px-3 py-1.5 text-sm">
                {paused ? t('resume') : t('pause')}
              </button>
            )}
            {onStopSummarize && (
              <button type="button" onClick={onStopSummarize} className="px-3 py-1.5 text-sm text-red-700">
                {t('planReviewStopSummarize')}
              </button>
            )}
            <button
              onClick={handleDownloadDialogue}
              className="flex items-center gap-1.5 px-3 py-1.5 text-sm text-gray-600 dark:text-gray-300 hover:text-gray-900 dark:hover:text-gray-100 hover:bg-gray-100 dark:hover:bg-gray-800 rounded-lg transition-colors"
            >
              <FileDown className="w-4 h-4" />
              {t('planReviewDownloadLog')}
            </button>
          </div>
        </div>
        {escalation && (
          <div className="px-6 pt-4">
            <EscalationBanner
              escalation={escalation}
              countdown={timingSource ? -1 : countdownSecondsFor(escalation, -1)}
            />
          </div>
        )}
        {timingSource && (
          <div className="px-6 pt-4">
            <GateTimingNotice gate="plan" timingSource={timingSource} />
          </div>
        )}
        {!actionsReady && (
          <div className="mx-6 mt-4 rounded-lg border border-slate-300 bg-slate-50 px-4 py-2 text-sm text-slate-700 dark:border-slate-600 dark:bg-slate-800/60 dark:text-slate-200">
            {actionReadiness === 'failed'
              ? t('gatePresentationPrepareFailed')
              : actionReadiness === 'received'
                ? t('gateAnswerReceived')
                : t('gatePresentationPreparing')}
            {actionReadiness === 'received' && !paused && (
              <div className="mt-2 flex gap-4">
                {onRetryAnswer && <button type="button" onClick={onRetryAnswer}>{t('gateAnswerResumeManual')}</button>}
                {onWithdrawAnswer && <button type="button" onClick={onWithdrawAnswer}>{t('planReviewWithdrawAnswer')}</button>}
              </div>
            )}
          </div>
        )}
        {hardWait && (
          <div className="mx-6 mt-4 rounded-lg border border-amber-300 bg-amber-50 p-4 dark:border-amber-700 dark:bg-amber-950/40">
            <div className="flex items-start gap-2">
              <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-600 dark:text-amber-400" />
              <div className="space-y-2 text-sm text-amber-900 dark:text-amber-200">
                <p className="font-medium">{t('planReviewHardWaitTitle')}</p>
                <p>{t('planReviewHardWaitBody')}</p>
                {triggerCode && <p>{triggerCode}</p>}
                {triggerDetail && <p className="whitespace-pre-wrap">{triggerDetail}</p>}
                <label className="flex items-start gap-2">
                  <input
                    type="checkbox"
                    className="mt-1"
                    checked={hardWaitConfirmed}
                    onChange={event => setHardWaitConfirmed(event.target.checked)}
                  />
                  <span>{t('planReviewHardWaitConfirm')}</span>
                </label>
              </div>
            </div>
          </div>
        )}
        <div className="flex-1 overflow-y-auto px-6 py-4 space-y-4">
          {Boolean(sampleConflicts?.length) && (
            <aside className="rounded border border-blue-200 p-3 text-sm">
              <p className="font-medium">{t('planReviewSampleAdvisory')}</p>
              <ul className="list-disc pl-5">
                {sampleConflicts?.map((item, index) => (
                  <li key={index}>{t('planReviewSampleCounts', {
                    group: String(item.group || item.group_id || ''), modality: String(item.modality || ''),
                    detected: String(item.detected_count ?? ''), declared: String(item.declared_count ?? ''),
                  })}</li>
                ))}
              </ul>
            </aside>
          )}
          {deliverables.length > 0 && (
            <div className="mt-3 rounded border border-slate-200 p-3 text-xs dark:border-slate-700">
              <h4 className="font-medium text-slate-800 dark:text-slate-200">
                {t('planReviewDeliverables')} ({deliverables.length})
              </h4>
              <ul className="mt-1 list-disc space-y-0.5 pl-5 text-slate-600 dark:text-slate-300">
                {deliverables.map(item => (
                  <li key={item.id}>
                    <span className="font-mono text-slate-500">{item.id}</span>
                    {' · '}{item.kind}{' · '}{item.text}
                  </li>
                ))}
              </ul>
            </div>
          )}
          {hasTextBody && (
            <div className="rounded-lg border border-gray-200 dark:border-gray-700 p-4">
              <h3 className="text-sm font-medium text-gray-900 dark:text-gray-100 mb-2">
                {t('planReviewDocument')}
              </h3>
              <MarkdownContent content={plan.body || ''} />
              {plan.change_explanation && (
                <div className="mt-3 rounded bg-amber-50 p-3 text-sm text-amber-900">
                  <span className="font-medium">{t('planReviewChangeExplanation')}: </span>
                  {plan.change_explanation}
                </div>
              )}

              {plan.approved_by && (
                <p className="mt-2 text-xs text-gray-500">
                  {t('planReviewApprovedBy')}: {plan.approved_by}
                </p>
              )}
              {cohortDeclaration && (
                <div className="mt-3 rounded border border-slate-200 p-3 text-xs dark:border-slate-700">
                  <h4 className="font-medium text-slate-800 dark:text-slate-200">
                    {t('batchCohortDeclaration')}
                  </h4>
                  <p className="mt-1 text-slate-600 dark:text-slate-300">
                    {cohortDeclaration.scope}
                    {cohortDeclaration.excludedSamples.length
                      ? ` · excluded samples: ${cohortDeclaration.excludedSamples.join(', ')}`
                      : ''}
                    {cohortDeclaration.excludedGroups.length
                      ? ` · excluded groups: ${cohortDeclaration.excludedGroups.join(', ')}`
                      : ''}
                    {cohortDeclaration.regrouping ? ` · ${cohortDeclaration.regrouping}` : ''}
                    {cohortDeclaration.subsetRule ? ` · ${cohortDeclaration.subsetRule}` : ''}
                  </p>
                  {cohortDeclaration.mandateVersion != null && (
                    <p className="mt-1 text-slate-500">
                      mandate v{cohortDeclaration.mandateVersion}
                    </p>
                  )}
                  <p className="mt-1 text-slate-600 dark:text-slate-300">
                    {cohortDeclaration.labelsVerified === true
                      ? t('batchCohortLabelsVerified')
                      : cohortDeclaration.labelsVerified === false
                        ? t('batchCohortLabelsUnverified')
                        : t('batchCohortLabelsUnknown')}
                  </p>
                  {cohortDeclaration.labelsSourceChanged === true && (
                    <p className="mt-1 text-amber-700 dark:text-amber-400">
                      {t('batchCohortLabelsSourceChanged')}
                    </p>
                  )}
                </div>
              )}
            </div>
          )}
          {!hasTextBody && plan.overview && (
            <div className="bg-blue-50 rounded-lg p-4">
              <h3 className="text-sm font-medium text-blue-900 mb-1">{t('planReviewOverview')}</h3>
              <p className="text-sm text-blue-800">{plan.overview}</p>
            </div>
          )}
          {!hasTextBody && (
          <div>
            <h3 className="text-sm font-medium text-gray-900 mb-2">
              {t('planReviewSteps', { n: plan.steps.length })}
            </h3>
            <div className="space-y-2">
              {plan.steps.map((step) => {
                const isExpanded = expandedSteps.has(step.id)
                const statusColors: Record<string, string> = {
                  completed: 'bg-green-100 text-green-800',
                  in_progress: 'bg-blue-100 text-blue-800',
                  skipped: 'bg-gray-100 text-gray-600',
                  pending: 'bg-gray-50 text-gray-700',
                }
                const statusBadge = statusColors[step.status] || statusColors.pending
                return (
                  <div key={step.id} className="border border-gray-200 rounded-lg overflow-hidden">
                    <button
                      onClick={() => toggleStep(step.id)}
                      className="w-full flex items-center gap-3 px-4 py-3 text-left hover:bg-gray-50 transition-colors"
                    >
                      <span className="flex items-center gap-2 flex-1 min-w-0">
                        <span className={`inline-flex items-center px-2 py-0.5 rounded text-xs font-medium ${statusBadge}`}>
                          Step {step.id}
                        </span>
                        <span className="text-sm font-medium text-gray-900 truncate">
                          {step.title}
                        </span>
                      </span>
                      {isExpanded ? (
                        <ChevronUp className="w-4 h-4 text-gray-400 shrink-0" />
                      ) : (
                        <ChevronDown className="w-4 h-4 text-gray-400 shrink-0" />
                      )}
                    </button>
                    {isExpanded && (
                      <div className="px-4 pb-3 space-y-2 text-sm">
                        <div>
                          <span className="text-gray-500">{t('planReviewMethod')}</span>
                          <span className="text-gray-900">{step.method}</span>
                        </div>
                        {step.input && (
                          <div>
                            <span className="text-gray-500">{t('planReviewInput')}</span>
                            <span className="text-gray-900">{step.input}</span>
                          </div>
                        )}
                        {step.expected_output && (
                          <div>
                            <span className="text-gray-500">{t('planReviewExpectedOutput')}</span>
                            <span className="text-gray-900">{step.expected_output}</span>
                          </div>
                        )}
                        {step.figure_requirements && step.figure_requirements.length > 0 && (
                          <div>
                            <span className="text-gray-500">{t('planReviewRequiredFigures')}</span>
                            <span className="text-gray-900">
                              {step.figure_requirements.map((requirement) => (
                                `${requirement.figure_type} ×${requirement.minimum_count}` +
                                (requirement.description ? ` — ${requirement.description}` : '') +
                                (requirement.platform_baseline ? ` [platform: ${requirement.platform_baseline}]` : '')
                              )).join('; ')}
                            </span>
                          </div>
                        )}
                        {step.allow_text_only && (
                          <div>
                            <span className="text-gray-500">{t('planReviewVisualPolicy')}</span>
                            <span className="text-gray-900">
                              {t('planReviewTextOnlyException')}
                              {step.text_only_reason ? ` — ${step.text_only_reason}` : ''}
                            </span>
                          </div>
                        )}
                        {step.rationale && (
                          <div>
                            <span className="text-gray-500">{t('planReviewRationale')}</span>
                            <span className="text-gray-900">{step.rationale}</span>
                          </div>
                        )}
                        {step.depends_on.length > 0 && (
                          <div>
                            <span className="text-gray-500">{t('planReviewDependsOn')}</span>
                            <span className="text-gray-900">{step.depends_on.join(', ')}</span>
                          </div>
                        )}
                      </div>
                    )}
                  </div>
                )
              })}
            </div>
          </div>
          )}
          {plan.key_decision_points.length > 0 && (
            <div>
              <h3 className="text-sm font-medium text-gray-900 mb-2">{t('planReviewKeyDecisions')}</h3>
              <div className="flex flex-wrap gap-2">
                {plan.key_decision_points.map((dp, i) => (
                  <span key={i} className="inline-flex items-center px-2.5 py-1 rounded-full bg-amber-100 text-amber-800 text-xs font-medium">
                    {dp}
                  </span>
                ))}
              </div>
            </div>
          )}
          {plan.expected_runtime && (
            <div className="text-sm text-gray-500">
              {t('planReviewEstimatedTime')} {plan.expected_runtime}
            </div>
          )}
          {showModifyInput && (
            <div className="space-y-3">
              <textarea
                value={userInput}
                onChange={(e) => setUserInput(e.target.value)}
                placeholder={t('planReviewPlaceholder')}
                rows={3}
                className="w-full rounded-lg border border-gray-300 px-3 py-2 text-sm focus:border-blue-500 focus:ring-1 focus:ring-blue-500 outline-none resize-none"
              />
              <div className="rounded-lg border border-gray-200 p-3 dark:border-gray-700">
                <div className="mb-2 flex items-center justify-between">
                  <h4 className="text-sm font-medium text-gray-900 dark:text-gray-100">
                    {t('planReviewDeliverables')} ({deliverableRows.length}/{maxDeliverables})
                  </h4>
                  <div className="flex gap-2 text-xs">
                    <button
                      type="button"
                      onClick={addDeliverableRow}
                      disabled={deliverableRows.length >= maxDeliverables || deliverableRows.some(r => r.remove)}
                      className="text-blue-700 hover:underline disabled:opacity-50"
                    >
                      {t('planReviewDeliverableAdd')}
                    </button>
                    <button
                      type="button"
                      onClick={clearDeliverables}
                      disabled={!hasDeliverableBaseline}
                      className="text-amber-700 hover:underline disabled:opacity-50"
                    >
                      {t('planReviewDeliverableClear')}
                    </button>
                    {deliverableRowsDirty && (
                      <button type="button" onClick={resetDeliverables} className="text-gray-600 hover:underline">
                        {t('planReviewDeliverableReset')}
                      </button>
                    )}
                  </div>
                </div>
                <div className="space-y-2">
                  {deliverableRows.map((row) => (
                    <div key={row.key} className="flex items-center gap-2">
                      <input
                        value={row.id}
                        onChange={e => updateDeliverableRow(row.key, { id: e.target.value })}
                        placeholder="id"
                        aria-label={t('planReviewDeliverableId')}
                        maxLength={80}
                        disabled={row.remove}
                        className="w-28 rounded border border-gray-300 px-2 py-1 text-xs disabled:bg-gray-100"
                      />
                      <select
                        value={row.kind}
                        onChange={e => updateDeliverableRow(row.key, { kind: e.target.value as typeof row.kind })}
                        aria-label={t('planReviewDeliverableKind')}
                        disabled={row.remove}
                        className="rounded border border-gray-300 px-1 py-1 text-xs disabled:bg-gray-100"
                      >
                        {deliverableKinds.map(kind => <option key={kind} value={kind}>{kind}</option>)}
                      </select>
                      <input
                        value={row.remove ? '' : row.text}
                        onChange={e => updateDeliverableRow(row.key, { text: e.target.value })}
                        placeholder={row.remove ? t('planReviewDeliverableClearPending') : t('planReviewDeliverableText')}
                        aria-label={t('planReviewDeliverableText')}
                        maxLength={500}
                        disabled={row.remove}
                        className="flex-1 rounded border border-gray-300 px-2 py-1 text-xs disabled:bg-gray-100"
                      />
                      <button
                        type="button"
                        onClick={() => (row.remove ? resetDeliverables() : removeDeliverableRow(row.key))}
                        className="px-1 text-xs text-gray-500 hover:text-red-600"
                      >
                        {row.remove ? t('planReviewDeliverableReset') : t('planReviewDeliverableRemove')}
                      </button>
                    </div>
                  ))}
                </div>
                {deliverableError && (
                  <p className="mt-2 text-xs text-red-600">{t('planReviewDeliverableInvalid')}: {deliverableError}</p>
                )}
                {!deliverableError && deliverableRowsDirty && (
                  <p className="mt-2 text-xs text-amber-700 dark:text-amber-400">
                    {t('planReviewDeliverableDirtyHint')}
                  </p>
                )}
              </div>
              <div className="flex justify-end gap-2">
                <button
                  onClick={() => { setShowModifyInput(false); setUserInput(''); resetDeliverables() }}
                  className="px-3 py-1.5 text-sm text-gray-600 hover:text-gray-900 transition-colors"
                >
                  {t('planReviewCancel')}
                </button>
                <button
                  onClick={handleSubmitModify}
                  disabled={submitting || !canSubmitModify || !actionsReady}
                  className="px-4 py-1.5 text-sm bg-amber-600 text-white rounded-lg hover:bg-amber-700 disabled:opacity-50 disabled:cursor-not-allowed transition-colors"
                >
                  {submitting ? t('planReviewSubmitting') : t('planReviewSubmitFeedback')}
                </button>
              </div>
            </div>
          )}
        </div>
        <div className="flex items-center justify-end gap-3 px-6 py-4 border-t border-gray-200 bg-gray-50">
          {!showModifyInput && (
            <button
              onClick={() => setShowModifyInput(true)}
              className="flex items-center gap-1.5 px-4 py-2 text-sm text-amber-700 hover:bg-amber-50 rounded-lg transition-colors"
            >
              <Edit3 className="w-4 h-4" />
              {t('planReviewModify')}
            </button>
          )}
          {!hardWait && (
            <button
              onClick={handleSkip}
              disabled={submitting || !actionsReady}
              className="px-4 py-2 text-sm text-gray-600 hover:text-gray-900 hover:bg-gray-100 rounded-lg transition-colors disabled:opacity-50"
            >
              {t('planReviewSkip')}
            </button>
          )}
          <button
            onClick={handleApprove}
            disabled={submitting || !actionsReady || (hardWait && !hardWaitConfirmed)}
            className="flex items-center gap-1.5 px-4 py-2 text-sm bg-green-600 text-white rounded-lg hover:bg-green-700 disabled:opacity-50 transition-colors"
          >
            <CheckCircle2 className="w-4 h-4" />
            {hardWait ? t('planReviewApproveHardWait') : t('planReviewApprove')}
          </button>
        </div>
      </div>
    </div>
  )
}
