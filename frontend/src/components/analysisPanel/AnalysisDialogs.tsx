import { useRef } from 'react'
import type { UploadedFileWithAgent } from '../RoundFeedbackDialog'
import { AnnotationConfirmationDialog } from '../AnnotationConfirmationDialog'
import ExplorationFailedDialog from '../ExplorationFailedDialog'
import {
  ExplorationReportDialog,
  type ExplorationReport,
} from '../ExplorationReportDialog'
import { IntegrationGatePanel } from '../IntegrationGatePanel'
import LlmModifySubDialog from '../LlmModifySubDialog'
import LlmTimeoutDialog from '../LlmTimeoutDialog'
import { PlanReviewDialog } from '../PlanReviewDialog'
import { RoundFeedbackDialog } from '../RoundFeedbackDialog'
import { StopDialog } from '../StopDialog'
import { TextInputDialog } from '../TextInputDialog'
import type { AnalysisPanelController } from './useAnalysisPanelController'
import type { PlanReviewData } from './types'
import { useGatePresentationPrepare } from './useGatePresentationPrepare'
import { useAppStore } from '../../stores/appStore'
import { withReportBranch } from '../../utils/reportBranch'
import {
  findCurrentPlanMessage, identityFromPlanData, isAnswerReceived,
  planReviewDataFromSession, presentationIdentityFromProtocol,
  presentationIdentityKey,
  type GatePresentationIdentity, type PlanPresentationPlan,
} from '../../utils/gatePresentation'
import {
  isNonLegacy, countdownSecondsFor, escalationForGate, escalationRequiresExplicitUser,
  planGateName, protocolCountdownSeconds, sessionGatePaused,
} from '../../utils/escalations'

interface AnalysisDialogsProps {
  controller: AnalysisPanelController
}

export function AnalysisDialogs({ controller }: AnalysisDialogsProps) {
  const {
    annotationData, currentSession, explorationFailedInfo,
    explorationReportData, feedbackRoundData, finalizeFromIntegration,
    handleChooseDirections, handleConfirmAnnotations, handleDialogSend, handleDialogSkip,
    handleExplorationFailedContinue, handleExplorationFailedGoToData,
    handleExplorationFailedStop, handleLetPiDecide, handleLetPiDecideIntegration,
    handleLlmModifyAgent, handleLlmResumeAfterModify, handleLlmRetry,
    handleLlmReturnToSettings, handleLlmReturnToTimeout, handleLlmSkip, handleLlmTerminate,
    handlePlanApprove, handlePlanModify, handlePlanSkip,
    handleSpeciesInput, handleSpeciesSkip, handleStop, handleStopDialogCancel,
    handleSupplementaryAnalysis, integrationGateData, isCurrentIntegrationGate,
    isSupplementaryRunning, language, llmFailureInfo, llmModifySaved, llmWaitSeconds, maxRounds,
    roundWaitSeconds, setShowAnnotationDialog, setShowExplorationDialog,
    setShowIntegrationGateDialog, setShowLlmTimeoutDialog,
    showAnnotationDialog, showExplorationDialog,
    showExplorationFailedDialog, showFeedbackDialog, showIntegrationGateDialog,
    showLlmTimeoutDialog, showPlanReviewDialog,
    showSpeciesInputDialog, setShowSpeciesInputDialog, showStopDialog,
    speciesInputInfo, stopping, submitIntegrationDirections,
    t, timeRemaining,
  } = controller

  // Keep the active round's draft while its dialog is closed for receipt processing.
  const roundDraft = useRef<{ key: string; message: string; files: UploadedFileWithAgent[] } | null>(null)
  const draftKey = JSON.stringify([currentSession?.id, currentSession?.restoreBranchId,
    feedbackRoundData?.round, currentSession?.gateProtocol?.instanceId])
  const annotationEscalation = escalationForGate(currentSession, 'annotation')
  const planEscalation = escalationForGate(currentSession, planGateName(currentSession))
  const directionEscalation = escalationForGate(currentSession, 'direction')
  const integrationEscalation = escalationForGate(currentSession, 'integration')
  const roundEscalation = escalationForGate(currentSession, 'round_acceptance')

  const anyGateOpen = showPlanReviewDialog || showAnnotationDialog
    || showExplorationDialog || showIntegrationGateDialog || showFeedbackDialog
  const gateProtocol = currentSession?.gateProtocol
  const storeVersion = useAppStore.getState().stateVersion
  const answerReceived = isAnswerReceived(gateProtocol)
  const currentPlanMessage = currentSession
    ? findCurrentPlanMessage(controller.messages, currentSession, storeVersion)
    : null
  const sessionPlanData = currentSession
    ? planReviewDataFromSession(currentSession, gateProtocol)
    : null
  const messagePlanData = currentPlanMessage?.data ?? null
  // A text plan message may omit the B8-lite checklist; the saved projection
  // of the same plan version then supplies it so the review shows it live.
  const messagePlanWithDeliverables = messagePlanData
    && !(messagePlanData.plan?.deliverables?.length)
    && sessionPlanData?.plan?.deliverables?.length
    && sessionPlanData.plan.id === messagePlanData.plan?.id
    ? {
        ...messagePlanData,
        plan: messagePlanData.plan
          ? { ...messagePlanData.plan, deliverables: sessionPlanData.plan.deliverables }
          : messagePlanData.plan,
      }
    : messagePlanData
  const planContentAvailable = Boolean(messagePlanData || sessionPlanData)
  const prepare = useGatePresentationPrepare({
    session: currentSession,
    enabled: anyGateOpen,
    needsContent: Boolean(
      showPlanReviewDialog
      && currentSession
      && currentSession.planFormat !== 'structured'
      && !planContentAvailable,
    ),
  })
  const preparedPlanData = prepare.data
  // The canonical prepare response is the only source of a cold plan body.
  // Keep the dialog in its loading state until that (or a matching message /
  // saved material) actually arrived; once it has, the real plan must render
  // even though ``/load`` carried no messages.
  const planContentLoading = Boolean(
    showPlanReviewDialog
    && currentSession
    && currentSession.planFormat !== 'structured'
    && !answerReceived
    && !planContentAvailable
    && !preparedPlanData,
  )
  const effectivePlanData = messagePlanWithDeliverables ?? preparedPlanData ?? sessionPlanData
  const effectivePlanIdentity: GatePresentationIdentity | null = effectivePlanData
    ? identityFromPlanData(effectivePlanData)
    : presentationIdentityFromProtocol(gateProtocol)
  const prepareRequired = Boolean(currentSession) && anyGateOpen
    && currentSession?.planFormat !== 'structured'
    && !gateProtocol?.presentationReady && !answerReceived
  const prepareSatisfied = !prepareRequired
    || prepare.status === 'ready'
    || Boolean(gateProtocol?.presentationReady)
  const actionsReady = !answerReceived && prepareSatisfied && !planContentLoading
  const prepareFailed = !answerReceived && prepare.status === 'failed'
    && (!gateProtocol?.presentationReady || planContentLoading)
  const gatePaused = Boolean(currentSession && sessionGatePaused(currentSession, gateProtocol))
  const actionReadiness = answerReceived
    ? 'received' as const
    : prepareFailed
      ? 'failed' as const
      : actionsReady ? 'ready' as const : 'preparing' as const
  const gateIdentityKey = presentationIdentityKey(
    presentationIdentityFromProtocol(gateProtocol),
  )
  const planIdentityKey = presentationIdentityKey(effectivePlanIdentity)
  const placeholderPlan: PlanPresentationPlan = {
    id: gateProtocol?.planId ?? '',
    phase: currentSession?.analysisPhase ?? '',
    stage: '',
    body: '',
    overview: '',
    steps: [],
    key_decision_points: [],
    expected_runtime: '',
    status: '',
    deliverables: [],
  }
  const planDialogData: PlanReviewData = effectivePlanData ?? {
    plan: placeholderPlan,
    content_loading: true,
    plan_id: gateProtocol?.planId ?? null,
    gate_instance_id: gateProtocol?.instanceId ?? null,
    presentation_revision: gateProtocol?.presentationRevision ?? null,
    hard_wait: Boolean(gateProtocol?.hardWait),
    hard_wait_reason: gateProtocol?.hardWaitReason ?? null,
    requires_explicit_user: Boolean(gateProtocol?.requiresExplicitUser),
  }
  // The prepare material is current for this presentation; the published
  // protocol carries the same cause after load/state sync.
  const planTimingSource = planDialogData.timing_source ?? (
    gateProtocol?.gate === planGateName(currentSession)
      ? gateProtocol.timingSource ?? null
      : null
  )

  // Any gate presentation flagged as hard wait must show the explicit
  // confirmation control even when the row itself is not a hard/authority row.
  const gateHardWait = Boolean(
    gateProtocol?.hardWait || gateProtocol?.requiresExplicitUser,
  )
  const planHardWait = Boolean(
    gateProtocol?.hardWait
    || planDialogData.hard_wait
    || planDialogData.requires_explicit_user
    || escalationRequiresExplicitUser(planEscalation),
  )
  const planLegacyFallback = planEscalation
    ? countdownSecondsFor(planEscalation, -1)
    : planDialogData.wait_seconds != null
      ? planDialogData.wait_seconds
      : roundWaitSeconds
  // The row owns its captured soft/round timer. A native question without
  // a row uses the gate presentation, including the server's new deadline.
  const countdownFor = (gate: string, row: typeof planEscalation, fallback: number) => {
    if (row?.deadlineAt && !escalationRequiresExplicitUser(row)
      && !(gateProtocol?.gate === row.gate && (gateProtocol.hardWait || gateProtocol.requiresExplicitUser))) {
      return countdownSecondsFor(row, fallback)
    }
    return protocolCountdownSeconds(gateProtocol, gate, row ? countdownSecondsFor(row, fallback) : fallback)
  }
  const planCountdown = planHardWait || planTimingSource
    ? -1 : countdownFor(planGateName(currentSession), planEscalation, planLegacyFallback)
  const annotationCountdown = countdownFor('annotation', annotationEscalation, roundWaitSeconds)
  const directionCountdown = countdownFor('direction_selection', directionEscalation, roundWaitSeconds)
  const integrationCountdown = countdownFor('integration_selection', integrationEscalation, roundWaitSeconds)
  const roundCountdown = countdownFor('round_wait', roundEscalation, roundWaitSeconds)
  // The sticky gate restriction governs the gate's timer and delegated
  // decision; the ambient wall-clock status only removes the supplement exit.
  const gateSupplementaryBlocked = Boolean(
    currentSession?.roundLoopPublic?.gateSupplementaryBlocked,
  )
  const wallClockExhausted = Boolean(
    currentSession?.roundLoopPublic?.wallClockExhausted,
  )
  const supplementBlocked = gateSupplementaryBlocked || wallClockExhausted

  return (
    <>
      {/* Annotation Confirmation Dialog — shown during exploration when annotations need review */}
      {showAnnotationDialog && annotationData && currentSession && (
        <AnnotationConfirmationDialog
          annotations={annotationData.annotations || []}
          tissue={annotationData.tissue || ''}
          organism={annotationData.organism || ''}
          tissueSummary={annotationData.tissue_summary || ''}
          reportHtmlUrl={withReportBranch(annotationData.report_html_url || '', currentSession.restoreBranchId) || undefined}
          detailedReportUrl={withReportBranch(annotationData.detailed_report_url || '', currentSession.restoreBranchId) || undefined}
          validationStatus={annotationData.validation_status}
          validationSummary={annotationData.validation_summary}
          validationTextSummary={annotationData.validation_text_summary}
          validationResult={annotationData.validation_result}
          reclusteringRecommendations={annotationData.reclustering_recommendations}
          proportionGroupLabels={annotationData.proportion_group_labels || []}
          proportionDimension={annotationData.proportion_dimension || 'group'}
          language={language}
          countdownSeconds={annotationCountdown}
          onConfirm={handleConfirmAnnotations}
          onRequestSupplementary={(text, confirmed) => (
            handleSupplementaryAnalysis(text, 'annotation', confirmed)
          )}
          onStopSummarize={() => handleStop('summarize')}
          isSupplementaryRunning={isSupplementaryRunning}
          budgetBlocked={gateSupplementaryBlocked}
          supplementBlocked={supplementBlocked}
          escalation={annotationEscalation}
          autoSkipEnabled={!isNonLegacy(currentSession)}
          actionReadiness={actionReadiness}
          paused={gatePaused}
          hardWait={gateHardWait}
          presentationIdentityKey={gateIdentityKey}
          onClose={() => setShowAnnotationDialog(false)}
        />
      )}

      {/* Plan Review Dialog — shown when analysis plan needs user approval */}
      {showPlanReviewDialog && currentSession && (
        <PlanReviewDialog
          open={showPlanReviewDialog}
          plan={planDialogData.plan || null}
          cohortDeclaration={currentSession.cohortDeclarations?.find(
            item => item.id === planDialogData.plan?.cohort_declaration_id,
          ) ?? null}
          dialogueHtml={planDialogData.dialogue_html || ''}
          phase={planDialogData.phase || ''}
          round={planDialogData.round || currentSession.currentRound || 1}
          stage={planDialogData.stage || 'full'}
          countdownSeconds={planCountdown}
          triggerCode={planDialogData.trigger_code ?? gateProtocol?.triggerCode}
          triggerDetail={planDialogData.trigger_detail ?? gateProtocol?.triggerDetail}
          sampleConflicts={planDialogData.sample_conflicts ?? gateProtocol?.sampleConflicts}
          onRetryAnswer={controller.retryAnswerResume}
          onWithdrawAnswer={controller.withdrawGateAnswer}
          onPause={controller.handlePause}
          onResume={controller.handleResume}
          onStopSummarize={() => handleStop('summarize')}
          onApprove={confirmed => handlePlanApprove(confirmed, effectivePlanIdentity)}
          onSkip={origin => handlePlanSkip(origin, effectivePlanIdentity)}
          onModify={(input, confirmed) => (
            handlePlanModify(input, confirmed, effectivePlanIdentity)
          )}
          escalation={planEscalation}
          hardWait={planHardWait}
          autoSkipEnabled={!planHardWait && !planTimingSource && !isNonLegacy(currentSession)}
          actionReadiness={actionReadiness}
          paused={gatePaused}
          presentationIdentityKey={planIdentityKey}
          contentLoading={planContentLoading}
          timingSource={planTimingSource}
        />
      )}

      {/* Exploration Report Dialog — shown after Round 1 exploration completes */}
      {showExplorationDialog && explorationReportData && currentSession && (
        <ExplorationReportDialog
          report={(explorationReportData.report_a || explorationReportData) as ExplorationReport}
          roundSummary={explorationReportData.round_summary?.summary || ''}
          explorationReportUrl={withReportBranch(explorationReportData.html_url || '', currentSession.restoreBranchId) || undefined}
          detailedReportUrl={withReportBranch(explorationReportData.detailed_report_url || '', currentSession.restoreBranchId) || undefined}
          language={language}
          countdownSeconds={directionCountdown}
          onChooseDirections={handleChooseDirections}
          onLetPiDecide={handleLetPiDecide}
          onRequestSupplementary={(text, confirmed) => (
            handleSupplementaryAnalysis(text, 'direction', confirmed)
          )}
          onStopSummarize={() => handleStop('summarize')}
          isSupplementaryRunning={isSupplementaryRunning}
          budgetBlocked={gateSupplementaryBlocked}
          supplementBlocked={supplementBlocked}
          escalation={directionEscalation}
          autoSkipEnabled={!isNonLegacy(currentSession)}
          actionReadiness={actionReadiness}
          paused={gatePaused}
          hardWait={gateHardWait}
          presentationIdentityKey={gateIdentityKey}
          onClose={() => setShowExplorationDialog(false)}
        />
      )}

      {isCurrentIntegrationGate && integrationGateData && (
        <IntegrationGatePanel
          cycle={integrationGateData.cycle}
          candidates={integrationGateData.candidates}
          onSubmit={submitIntegrationDirections}
          onFinalize={finalizeFromIntegration}
          onLetPiDecide={handleLetPiDecideIntegration}
          countdownSeconds={integrationCountdown}
          language={language}
          reportUrl={withReportBranch(integrationGateData.html_url || '', currentSession?.restoreBranchId) || undefined}
          onClose={() => setShowIntegrationGateDialog(false)}
          open={showIntegrationGateDialog}
          escalation={integrationEscalation}
          autoSkipEnabled={!isNonLegacy(currentSession)}
          actionReadiness={actionReadiness}
          paused={gatePaused}
          hardWait={gateHardWait}
          presentationIdentityKey={gateIdentityKey}
        />
      )}

      {/* Round Feedback Dialog — shown after each round completes (not during exploration
          report, and never at the integration gate, which has its own IntegrationGatePanel).
          The integration exclusion is also enforced upstream where showFeedbackDialog is set;
          this render-level guard defends against stale state on reconnect/rehydrate. */}
      {showFeedbackDialog && !showExplorationDialog
        && !(isCurrentIntegrationGate && integrationGateData)
        && feedbackRoundData && feedbackRoundData.phase !== 'integration'
        && currentSession && !llmFailureInfo && (
        <RoundFeedbackDialog
          key={draftKey}
          savedDraft={roundDraft.current?.key === draftKey ? roundDraft.current : undefined}
          onDraftChange={draft => { roundDraft.current = { key: draftKey, ...draft } }}
          roundNumber={feedbackRoundData.round}
          maxRounds={maxRounds}
          roundSummary={feedbackRoundData}
          reportUrl={feedbackRoundData.reportSegmentId
            ? withReportBranch(
              `/api/session/${currentSession.id}/round-report/${encodeURIComponent(feedbackRoundData.reportSegmentId)}/html`,
              currentSession.restoreBranchId,
            ) : undefined}
          language={language}
          countdownSeconds={roundCountdown}
          treatmentGroups={currentSession.treatmentGroups || []}
          onSend={handleDialogSend}
          onSkip={handleDialogSkip}
          onRequestSupplementary={(text, confirmed) => (
            handleSupplementaryAnalysis(text, 'round', confirmed)
          )}
          isSupplementaryRunning={isSupplementaryRunning}
          budgetBlocked={gateSupplementaryBlocked}
          supplementBlocked={supplementBlocked}
          onStopImmediate={() => handleStop('immediate')}
          onStopSummarize={() => handleStop('summarize')}
          escalation={roundEscalation}
          autoSkipEnabled={!isNonLegacy(currentSession)}
          actionReadiness={actionReadiness}
          paused={gatePaused}
          hardWait={gateHardWait}
          presentationIdentityKey={gateIdentityKey}
          presentationIdentity={presentationIdentityFromProtocol(gateProtocol)}
        />
      )}

      {/* Stop Confirmation Dialog */}
      {showStopDialog && (
        <StopDialog
          onStopImmediate={() => handleStop('immediate')}
          onStopSummarize={() => handleStop('summarize')}
          onClose={handleStopDialogCancel}
          stopping={stopping}
          language={language}
        />
      )}

      {/* LLM Timeout Dialog */}
      {llmFailureInfo && (
        <LlmTimeoutDialog
          open={showLlmTimeoutDialog}
          llmFailureInfo={llmFailureInfo}
          timeRemaining={timeRemaining}
          hasCountdown={llmWaitSeconds > 0}
          onRetry={handleLlmRetry}
          onModifyAgent={handleLlmModifyAgent}
          onTerminate={handleLlmTerminate}
          onSkip={handleLlmSkip}
          onClose={() => setShowLlmTimeoutDialog(false)}
          language={language}
        />
      )}

      {/* LLM Modify Sub-Dialog */}
      {llmModifySaved && llmFailureInfo && !showLlmTimeoutDialog && (
        <LlmModifySubDialog
          onResume={handleLlmResumeAfterModify}
          onReturnToSettings={handleLlmReturnToSettings}
          onReturnToTimeout={handleLlmReturnToTimeout}
          language={language}
        />
      )}

      {/* Species Input Dialog */}
      {showSpeciesInputDialog && speciesInputInfo && currentSession && (
        <TextInputDialog
          title={speciesInputInfo.source === 'pi_inference'
            ? t('speciesInputTitle')
            : t('speciesGeneValidationTitle')}
          description={speciesInputInfo.context || ''}
          suggestions={speciesInputInfo.suggestions}
          placeholder={speciesInputInfo.source === 'pi_inference'
            ? t('speciesInputPlaceholder')
            : t('speciesGeneValidationPlaceholder')}
          language={language}
          countdownSeconds={-1}
          resetKey={`${speciesInputInfo.source}:${speciesInputInfo.prompt_id || speciesInputInfo.promptId || ''}`}
          onSubmit={handleSpeciesInput}
          onSkip={handleSpeciesSkip}
          skipLabel={t('speciesInputSkip')}
          onClose={() => setShowSpeciesInputDialog(false)}
        />
      )}

      {/* Exploration Failed Dialog (likely a data problem) */}
      {showExplorationFailedDialog && explorationFailedInfo && currentSession && (
        <ExplorationFailedDialog
          open={showExplorationFailedDialog}
          info={explorationFailedInfo}
          language={language}
          onGoToData={handleExplorationFailedGoToData}
          onContinue={handleExplorationFailedContinue}
          onStop={handleExplorationFailedStop}
        />
      )}

    </>
  )
}
