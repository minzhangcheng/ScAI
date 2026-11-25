import type { ResumeOutcome } from '../../../hooks/api/session/useSessionAnalysis'
import { useCallback, useRef } from 'react'

import { apiFetch, generateId } from '../../../hooks/useApi'
import { ApiError } from '../../../hooks/api/client'
import { useAppStore, type Session } from '../../../stores/appStore'
import { translations } from '../../../i18n/translations'
import { gatePresentationIdentity } from '../../../utils/escalations'
import {
  answerReceiptFromResponse, presentationIdentityFromProtocol,
  samePresentationIdentity, type GatePresentationIdentity,
  type ResumeExpectation,
} from '../../../utils/gatePresentation'
import {
  hardWaitRejectionCode, isStalePresentationError, refreshGatePresentation,
} from '../../../utils/gateErrors'
import { chatOwnerKey } from '../../../utils/chatOwnership'
import type { PauseOutcome } from '../../../hooks/api/session/useSessionAnalysis'
import type { UploadedFileWithAgent } from '../../RoundFeedbackDialog'

interface StartActionOptions {
  /** Exact session/branch owner captured by the rendered controls. */
  ownerKey: string | null
  readMode: boolean
  translatedReadModeRestriction: string
  translatedApiKeyInvalid: string
  authRole?: string
  showConfigPanel: (() => void) | null
  checkStatus: () => Promise<{ configured: boolean }>
  saveConfig: () => Promise<unknown>
  validateApiKey: () => Promise<{ valid: boolean; message?: string; uncertain?: boolean }>
  validateSavedConfig: () => Promise<{ valid: boolean; message?: string; uncertain?: boolean }>
  validateUserSavedConfig: () => Promise<{ valid: boolean; message?: string; uncertain?: boolean }>
  startAnalysis: () => Promise<string[]>
  notifySyncFailures: (failures: string[]) => void
  wsConnect: (() => void) | null
  addMessage: ReturnType<typeof useAppStore.getState>['addMessage']
  setValidating: (value: boolean) => void
  setShowValidationDialog: (value: boolean) => void
  setValidationMessage: (value: string) => void
  setValidationUncertain: (value: boolean) => void
}

export function useAnalysisPanelStartActions(options: StartActionOptions) {
  const activeOwner = () => {
    const session = useAppStore.getState().currentSession
    return chatOwnerKey(session?.id, session?.restoreBranchId)
  }

  const handleStart = async () => {
    const ownerKey = options.ownerKey
    if (!ownerKey || activeOwner() !== ownerKey) return
    if (options.readMode) {
      alert(options.translatedReadModeRestriction)
      return
    }
    try {
      options.setValidating(true)
      let validation: { valid: boolean; message?: string; uncertain?: boolean }
      if (options.authRole === 'admin') {
        const { apiConfig, apiConfigured } = useAppStore.getState()
        if (!apiConfig.apiKey && !apiConfigured) {
          if (activeOwner() === ownerKey) options.setValidating(false)
          options.showConfigPanel?.()
          return
        }
        if (apiConfig.apiKey) {
          const status = await options.checkStatus()
          if (activeOwner() !== ownerKey) return
          if (!status.configured) await options.saveConfig()
          if (activeOwner() !== ownerKey) return
          validation = await options.validateApiKey()
        } else {
          validation = await options.validateSavedConfig()
        }
      } else {
        validation = await options.validateUserSavedConfig()
      }
      if (activeOwner() !== ownerKey) return
      options.setValidating(false)
      if (validation.valid) {
        const failures = await options.startAnalysis()
        if (activeOwner() !== ownerKey) return
        if (failures) options.notifySyncFailures(failures)
        setTimeout(() => {
          if (activeOwner() === ownerKey) options.wsConnect?.()
        }, 100)
      } else {
        if (activeOwner() !== ownerKey) return
        options.setValidationMessage(validation.message || options.translatedApiKeyInvalid)
        options.setValidationUncertain(validation.uncertain || false)
        options.setShowValidationDialog(true)
      }
    } catch (error: any) {
      if (activeOwner() !== ownerKey) return
      options.setValidating(false)
      console.error('Failed to start analysis:', error)
      options.addMessage({
        id: generateId(),
        type: 'error',
        content: `Failed to start analysis: ${error?.message || String(error)}`,
        timestamp: new Date().toISOString(),
      })
    }
  }

  const handleIgnoreValidationError = async () => {
    const ownerKey = options.ownerKey
    if (!ownerKey || activeOwner() !== ownerKey) return
    options.setShowValidationDialog(false)
    try {
      const failures = await options.startAnalysis()
      if (activeOwner() !== ownerKey) return
      if (failures) options.notifySyncFailures(failures)
      setTimeout(() => {
        if (activeOwner() === ownerKey) options.wsConnect?.()
      }, 100)
    } catch (error: any) {
      if (activeOwner() !== ownerKey) return
      console.error('Failed to start analysis:', error)
      options.addMessage({
        id: generateId(),
        type: 'error',
        content: `Failed to start analysis: ${error?.message || String(error)}`,
        timestamp: new Date().toISOString(),
      })
    }
  }

  const handleReconfigureFromValidation = () => {
    if (!options.ownerKey || activeOwner() !== options.ownerKey) return
    options.setShowValidationDialog(false)
    options.showConfigPanel?.()
  }

  return { handleStart, handleIgnoreValidationError, handleReconfigureFromValidation }
}

interface LifecycleActionOptions {
  currentSession: Session | null
  language: string
  isForwardResumeBlocked: () => boolean
  addMessage: ReturnType<typeof useAppStore.getState>['addMessage']
  resumeAnalysis: (expected?: ResumeExpectation) => Promise<void | ResumeOutcome>
  continueRound: () => Promise<void | ResumeOutcome>
  pauseAnalysis: () => Promise<PauseOutcome | void>
  stopAnalysis: (action: 'immediate' | 'summarize') => Promise<void>
  wsConnected: boolean
  wsConnect: (() => void) | null
  setShowFeedbackDialog: (show: boolean) => void
  setStopping: (stopping: boolean) => void
  setShowStopDialog: (show: boolean) => void
}

// §7.3: one attachment reference is `{type, filename, id?}`.  A data upload
// carries the DataFile id the answer applies; a generic attachment is
// referenced by the name the server stored it under.
interface UploadedAttachmentRef {
  type: string
  filename: string
  id?: string
}

/**
 * Upload cache for one dialog draft.
 *
 * The key is the *file's* fingerprint, never the feedback text: editing the
 * message and pressing send again must reuse the attachment that already
 * exists on the server instead of uploading it twice.  A fingerprint that
 * leaves the draft loses its entry (and with it a stale reference).  A failed
 * upload keeps its entry and therefore its client_upload_id, so retrying the
 * same file replays the idempotent upload instead of creating a second one.
 */
interface AttachmentUpload {
  clientUploadId: string
  reference?: UploadedAttachmentRef
}

function attachmentFingerprint(entry: UploadedFileWithAgent): string {
  // Name, size and lastModified identify the bytes; the rest identifies what
  // those bytes mean (target agent, group, sample, declared type).
  return JSON.stringify([
    entry.file.name,
    entry.file.size,
    entry.file.lastModified,
    entry.targetAgent,
    entry.groupId ?? '',
    entry.sampleNumber ?? '',
    entry.dataType ?? '',
  ])
}

function attachmentSection(targetAgent: string): 'pathology' | 'sequencing' | 'biochemistry' | null {
  if (targetAgent === 'pathology') return 'pathology'
  if (targetAgent === 'bioinformatics') return 'sequencing'
  if (targetAgent === 'biochemistry') return 'biochemistry'
  return null
}

function attachmentReference(
  entry: UploadedFileWithAgent,
  section: 'pathology' | 'sequencing' | 'biochemistry' | null,
  response: any,
): UploadedAttachmentRef {
  const type = entry.file.type.startsWith('image/') ? 'image' : 'file'
  const filename = String(response?.data?.filename ?? entry.file.name)
  if (!section) return { type, filename }
  // An analysis input is referenced by the DataFile id the answer applies.
  const id = response?.data?.file_id
  return id == null ? { type, filename } : { type, filename, id: String(id) }
}

function roundAnswerDigest(
  message: string,
  files: UploadedFileWithAgent[],
  clearQueue: boolean,
): string {
  // Identity of the *answer* the user wrote, not of the upload result: a retry
  // after a lost response reuses the same client_request_id, and the
  // attachments keep their own stable ids (see attachmentFingerprint), so
  // editing only the text still replays the answer instead of applying twice.
  return JSON.stringify([
    message,
    files.map(entry => [
      entry.file.name,
      entry.file.size,
      entry.file.lastModified,
      entry.targetAgent,
      entry.groupId ?? '',
      entry.sampleNumber ?? '',
      entry.dataType ?? '',
    ]),
    clearQueue,
  ])
}

export function useAnalysisPanelLifecycleActions(options: LifecycleActionOptions) {
  // One client_request_id per distinct answer draft. A retry after a lost
  // response reuses it; a new presentation (or an edited draft) gets a new id.
  const roundSubmissionRef = useRef<{ digest: string; id: string } | null>(null)
  // Attachments keep their own identity: fingerprint -> stable upload id and,
  // once published, the reference the answer should carry.
  const attachmentUploadsRef = useRef({ scope: '', files: new Map<string, AttachmentUpload>() })
  // The skip click has its own stable id: an empty answer is still one answer,
  // and a retry of the same click must replay rather than record a second one.
  const skipSubmissionRef = useRef<{ key: string; id: string } | null>(null)
  const activeOwner = () => {
    const session = useAppStore.getState().currentSession
    return chatOwnerKey(session?.id, session?.restoreBranchId)
  }

  const blockForwardResume = useCallback((): boolean => {
    if (!options.isForwardResumeBlocked()) return false
    options.addMessage({
      id: generateId(),
      type: 'error',
      content: options.language === 'zh'
        ? '当前内核状态与本会话记录的工作对不上，无法直接继续。请使用「恢复并继续」，它会回到最近一次保存的内核状态。'
        : 'Cannot continue: the kernel state does not match the work this session records. Use Recover, which returns to the last saved runtime.',
      timestamp: new Date().toISOString(),
    })
    return true
  }, [options.isForwardResumeBlocked, options.addMessage, options.language])

  // Surface gate-answer rejections: refresh a stale presentation once, but
  // report a hard-wait rejection (missing confirmation / forbidden skip)
  // verbatim instead of pretending the presentation expired.
  const reportGateAnswerError = useCallback(async (
    error: unknown, label: string, sessionId: string,
  ) => {
    const strings = options.language === 'zh' ? translations.zh : translations.en
    const hardWaitCode = hardWaitRejectionCode(error)
    let content: string
    if (hardWaitCode === 'hard_wait_skip_not_allowed') {
      content = strings.gateHardWaitSkipNotAllowed
    } else if (hardWaitCode === 'hard_wait_confirmation_required') {
      content = strings.gateHardWaitConfirmationRequired
    } else if (isStalePresentationError(error)) {
      await refreshGatePresentation(sessionId)
      content = strings.gatePresentationStaleRefresh
    } else {
      content = `${label}: ${error instanceof Error ? error.message : String(error)}`
    }
    options.addMessage({
      id: generateId(),
      type: 'error',
      content,
      timestamp: new Date().toISOString(),
    })
  }, [options.addMessage, options.language])

  const handleDialogSend = useCallback(async (
    message: string,
    files: UploadedFileWithAgent[],
    hardWaitConfirmed = false,
    presentationIdentity?: GatePresentationIdentity | null,
  ) => {
    const session = options.currentSession
    const ownerKey = chatOwnerKey(session?.id, session?.restoreBranchId)
    if (!session || !ownerKey || activeOwner() !== ownerKey || blockForwardResume()) return
    const protocolNow = useAppStore.getState().currentSession?.gateProtocol
    if (
      presentationIdentity
      && (!protocolNow || !samePresentationIdentity(
        presentationIdentity,
        presentationIdentityFromProtocol(protocolNow),
      ))
    ) {
      // The dialog rendered an older presentation. Keep the draft and make
      // the user review the refreshed one instead of answering the new gate
      // with text written against the old one.
      options.setShowFeedbackDialog(true)
      await reportGateAnswerError(
        new ApiError(409, 'stale_presentation', 'stale presentation'),
        options.language === 'zh' ? '发送反馈失败' : 'Failed to send input',
        session.id,
      )
      return
    }
    // Only the attachments still in this draft own a reference. Dropping a
    // file from the draft drops its cached upload, so its reference can never
    // ride along on a later answer.
    const uploadScope = JSON.stringify([ownerKey, session.currentRound, protocolNow?.instanceId])
    if (attachmentUploadsRef.current.scope !== uploadScope) {
      attachmentUploadsRef.current = { scope: uploadScope, files: new Map() }
    }
    const draftUploads = attachmentUploadsRef.current.files
    const liveFingerprints = new Set(files.map(attachmentFingerprint))
    for (const fingerprint of Array.from(draftUploads.keys())) {
      if (!liveFingerprints.has(fingerprint)) {
        draftUploads.delete(fingerprint)
      }
    }

    const uploadedData: UploadedAttachmentRef[] = []
    const rejected: Array<{ name: string; reason: string }> = []
    for (const entry of files) {
      if (activeOwner() !== ownerKey) return
      const fingerprint = attachmentFingerprint(entry)
      let upload = draftUploads.get(fingerprint)
      if (!upload) {
        upload = { clientUploadId: generateId() }
        draftUploads.set(fingerprint, upload)
      }
      if (upload.reference) {
        // Already on the server: editing the text must not re-upload it.
        uploadedData.push(upload.reference)
        continue
      }
      try {
        const formData = new FormData()
        formData.append('file', entry.file)
        // Stable across retries of this exact file: the server replays the
        // original reference instead of publishing a second copy.
        formData.append('client_upload_id', upload.clientUploadId)
        const section = attachmentSection(entry.targetAgent)
        let endpoint: string
        if (section) {
          formData.append('section', section)
          formData.append('data_type', entry.dataType || (section === 'biochemistry'
            ? (entry.file.type.startsWith('image/') ? 'image' : 'file')
            : 'user_upload'))
          if (entry.groupId) formData.append('group_id', entry.groupId)
          if (entry.sampleNumber != null) {
            formData.append('sample_number', String(entry.sampleNumber))
          }
          endpoint = `/session/${session.id}/upload/data`
        } else {
          endpoint = `/session/${session.id}/upload/file`
        }
        const response = await apiFetch<any>(endpoint, { method: 'POST', body: formData })
        upload.reference = attachmentReference(entry, section, response)
        uploadedData.push(upload.reference)
      } catch (error) {
        console.error(`Failed to upload ${entry.file.name}:`, error)
        // Keep the entry (and its client_upload_id); drop only the reference
        // so a retry uploads just this file, under the same id.
        delete upload.reference
        rejected.push({
          name: entry.file.name,
          reason: error instanceof Error ? error.message : String(error),
        })
      }
    }
    if (activeOwner() !== ownerKey) return
    const identity = presentationIdentity ?? presentationIdentityFromProtocol(
      session.gateProtocol,
    )
    const requestIdentity: Record<string, unknown> = presentationIdentity
      ? {
          origin: 'user',
          ...(presentationIdentity.instanceId
            ? { gate_instance_id: presentationIdentity.instanceId } : {}),
          ...(presentationIdentity.presentationRevision != null
            ? { presentation_revision: presentationIdentity.presentationRevision }
            : {}),
          ...(presentationIdentity.planId
            ? { plan_id: presentationIdentity.planId } : {}),
        }
      : gatePresentationIdentity(session, 'round_acceptance')
    const digest = JSON.stringify([
      ownerKey, identity.instanceId, identity.presentationRevision,
      roundAnswerDigest(message, files, false),
    ])
    if (!roundSubmissionRef.current
      || roundSubmissionRef.current.digest !== digest) {
      roundSubmissionRef.current = { digest, id: generateId() }
    }
    const clientRequestId = roundSubmissionRef.current.id
    if (rejected.length > 0) {
      const detail = rejected.map(item => `- ${item.name}: ${item.reason}`).join('\n')
      options.addMessage({
        id: generateId(),
        type: 'error',
        content: options.language === 'zh'
          ? `以下文件上传失败，消息尚未发送，分析未继续：\n${detail}\n请移除或替换这些文件后重试。`
          : `These files failed to upload, so nothing was sent and the analysis did not continue:\n${detail}\nRemove or replace them and try again.`,
        timestamp: new Date().toISOString(),
      })
      return
    }
    let inputAccepted = false
    try {
      if (activeOwner() !== ownerKey) return
      const response = await apiFetch<any>(`/session/${session.id}/human-input`, {
        method: 'POST',
        body: JSON.stringify({
          message,
          uploaded_files: uploadedData,
          target_agent: 'pi',
          ...requestIdentity,
          client_request_id: clientRequestId,
          ...(hardWaitConfirmed ? { hard_wait_confirmed: true } : {}),
        }),
      })
      inputAccepted = true
      if (activeOwner() !== ownerKey) return
      options.setShowFeedbackDialog(false)
      roundSubmissionRef.current = null
      // The same round instance may reopen after withdrawal and reuse these file references.
      const responseData = response?.data
      const escalationAnswer = typeof responseData?.escalation_id === 'string'
      const receipt = answerReceiptFromResponse(
        responseData && typeof responseData === 'object' ? responseData : null,
        identity,
        session,
      )
      if (receipt) {
        // The answer is durably received but has no consumer yet. Project the
        // receipt so the page shows the pending state and its resume hook can
        // start the workflow exactly once for this identity.
        const latest = useAppStore.getState().currentSession
        if (chatOwnerKey(latest?.id, latest?.restoreBranchId) === ownerKey) {
          const protocol = latest?.gateProtocol
          useAppStore.getState().updateSession({
            gateProtocol: {
              ...(protocol ?? {
                gate: receipt.gate,
                instanceId: null,
                mode: null,
                ready: false,
                questionRevision: null,
              }),
              gate: receipt.gate ?? protocol?.gate ?? null,
              instanceId: receipt.instanceId ?? protocol?.instanceId ?? null,
              presentationRevision:
                receipt.presentationRevision
                ?? protocol?.presentationRevision
                ?? null,
              planId: receipt.planId ?? protocol?.planId ?? null,
              answerState: 'answer_received',
              resumeRequired: receipt.resumeRequired,
              clientRequestId: receipt.clientRequestId,
              lineageId: receipt.lineageId ?? protocol?.lineageId ?? null,
              stateVersion: receipt.stateVersion ?? protocol?.stateVersion ?? null,
            },
          })
        }
      } else if (
        // An active workflow consumes this action directly. Only the cold
        // fallback still needs /resume to recreate a workflow owner; a gate
        // escalation answer is already durably acknowledged and must not be
        // turned into a second generic resume.
        !escalationAnswer
        && !responseData?.continuation_started
      ) {
        await options.resumeAnalysis()
      }
      if (activeOwner() === ownerKey && !options.wsConnected) {
        setTimeout(() => {
          if (activeOwner() === ownerKey) options.wsConnect?.()
        }, 100)
      }
    } catch (error) {
      console.error('Failed to send input:', error)
      if (isStalePresentationError(error)) {
        // The next click answers a different presentation: give it a fresh
        // request id. The draft itself stays in the still-open dialog.
        roundSubmissionRef.current = null
      }
      if (activeOwner() === ownerKey) {
        if (!inputAccepted) options.setShowFeedbackDialog(true)
        await reportGateAnswerError(
          error,
          options.language === 'zh' ? '发送反馈失败' : 'Failed to send input',
          session.id,
        )
      }
    }
  }, [
    options.currentSession,
    options.resumeAnalysis,
    options.wsConnected,
    options.wsConnect,
    options.setShowFeedbackDialog,
    options.addMessage,
    options.language,
    blockForwardResume,
    reportGateAnswerError,
  ])

  const handleDialogSkip = useCallback(async (hardWaitConfirmed = false) => {
    const session = options.currentSession
    const ownerKey = chatOwnerKey(session?.id, session?.restoreBranchId)
    if (!session || !ownerKey || activeOwner() !== ownerKey) return
    if (blockForwardResume()) {
      if (activeOwner() === ownerKey) options.setShowFeedbackDialog(false)
      return
    }
    options.setShowFeedbackDialog(false)
    try {
      if (activeOwner() !== ownerKey) return
      const row = (useAppStore.getState().currentSession?.escalations || [])
        .find(item => item.status === 'open' && item.gate === 'round_acceptance')
      if (row) {
        const protocol = useAppStore.getState().currentSession?.gateProtocol
        await apiFetch(
          `/session/${session.id}/escalations/${row.id}/answer`,
          {
            method: 'POST',
            body: JSON.stringify({
              action: { action: 'continue' },
              origin: 'user',
              expected_question_revision: row.questionRevision,
              expected_gate_instance_id: row.gateInstanceId ?? protocol?.instanceId,
              ...(protocol?.presentationRevision != null
                ? { presentation_revision: protocol.presentationRevision }
                : {}),
              ...(hardWaitConfirmed ? { hard_wait_confirmed: true } : {}),
            }),
          },
        )
        if (activeOwner() === ownerKey && !options.wsConnected) {
          options.wsConnect?.()
        }
        return
      }
      // §7.1.1: a legacy round "skip / continue" is an answer like any other.
      // It goes to /human-input with empty text and the identity of the
      // presentation the dialog rendered, never to /resume (which never
      // answers a gate). Only a cold session then needs one automatic Resume,
      // and that is the receipt's `resume_required`, handled by the page's
      // resume hook.
      const protocolNow = useAppStore.getState().currentSession?.gateProtocol
      const identity = presentationIdentityFromProtocol(session.gateProtocol ?? protocolNow)
      const clickKey = JSON.stringify([
        ownerKey, identity?.gate ?? 'round_acceptance',
        identity?.instanceId ?? null,
        identity?.presentationRevision ?? null,
        Boolean(hardWaitConfirmed),
      ])
      if (!skipSubmissionRef.current || skipSubmissionRef.current.key !== clickKey) {
        skipSubmissionRef.current = { key: clickKey, id: generateId() }
      }
      const skipClientRequestId = skipSubmissionRef.current
        ? skipSubmissionRef.current.id
        : generateId()
      const response = await apiFetch<any>(`/session/${session.id}/human-input`, {
        method: 'POST',
        body: JSON.stringify({
          message: '',
          uploaded_files: [],
          target_agent: 'pi',
          origin: 'user',
          ...(identity?.instanceId
            ? { gate_instance_id: identity.instanceId } : {}),
          ...(identity?.presentationRevision != null
            ? { presentation_revision: identity.presentationRevision } : {}),
          ...(identity?.planId ? { plan_id: identity.planId } : {}),
          client_request_id: skipClientRequestId,
          ...(hardWaitConfirmed ? { hard_wait_confirmed: true } : {}),
        }),
      })
      skipSubmissionRef.current = null
      if (activeOwner() !== ownerKey) return
      const responseData = response?.data
      const receipt = answerReceiptFromResponse(
        responseData && typeof responseData === 'object' ? responseData : null,
        identity,
        session,
      )
      if (receipt) {
        // The answer is durable but has no consumer yet: project it so the
        // page's resume hook starts the consumer exactly once for this
        // identity. A live gate consumes it itself and needs no resume.
        const latest = useAppStore.getState().currentSession
        if (chatOwnerKey(latest?.id, latest?.restoreBranchId) === ownerKey) {
          const protocol = latest?.gateProtocol
          useAppStore.getState().updateSession({
            gateProtocol: {
              ...(protocol ?? {
                gate: receipt.gate,
                instanceId: null,
                mode: null,
                ready: false,
                questionRevision: null,
              }),
              gate: receipt.gate ?? protocol?.gate ?? null,
              instanceId: receipt.instanceId ?? protocol?.instanceId ?? null,
              presentationRevision:
                receipt.presentationRevision
                ?? protocol?.presentationRevision
                ?? null,
              planId: receipt.planId ?? protocol?.planId ?? null,
              answerState: 'answer_received',
              resumeRequired: receipt.resumeRequired,
              clientRequestId: receipt.clientRequestId,
              lineageId: receipt.lineageId ?? protocol?.lineageId ?? null,
              stateVersion: receipt.stateVersion ?? protocol?.stateVersion ?? null,
            },
          })
        }
      }
      // §7.1.1: a skip is an answer, and `/resume` never answers a gate.  The
      // POST above already released a live round gate (`continuation_started`)
      // or committed a receipt whose `resume_required` the resume hook starts
      // exactly once.  Nothing is left for this click to resume; calling it
      // here would start a second consumer for an answer already owned.
      if (activeOwner() === ownerKey && !options.wsConnected) {
        setTimeout(() => {
          if (activeOwner() === ownerKey) options.wsConnect?.()
        }, 100)
      }
    } catch (error) {
      console.error('Failed to continue round:', error)
      const code = (error as { code?: string } | null)?.code
      if (isStalePresentationError(error) || code === 'supplementary_in_progress') {
        // The next click answers a different display: give it a fresh id and
        // refresh the retired one from the server.
        skipSubmissionRef.current = null
        await refreshGatePresentation(session.id)
      }
      if (activeOwner() === ownerKey) {
        options.setShowFeedbackDialog(true)
        await reportGateAnswerError(
          error,
          options.language === 'zh' ? '继续轮次失败' : 'Failed to continue round',
          session.id,
        )
      }
    }
  }, [
    options.currentSession, options.continueRound, options.wsConnected,
    options.wsConnect, options.setShowFeedbackDialog, options.addMessage,
    options.language, blockForwardResume, reportGateAnswerError,
  ])

  const handlePause = useCallback(async () => {
    const session = options.currentSession
    const ownerKey = chatOwnerKey(session?.id, session?.restoreBranchId)
    if (!session || !ownerKey || activeOwner() !== ownerKey) return
    const strings = options.language === 'zh' ? translations.zh : translations.en
    try {
      const outcome = await options.pauseAnalysis()
      if (activeOwner() !== ownerKey) return
      if (outcome && !outcome.applied) {
        if (outcome.reason === 'pause_not_acquired') {
          // Retryable refusal: the backend rolled its freeze back and the
          // analysis is still running. Say so; never pretend it paused.
          options.addMessage({
            id: generateId(),
            type: 'error',
            content: strings.pauseNotAcquired,
            timestamp: new Date().toISOString(),
          })
        }
        return
      }
    } catch (error) {
      if (activeOwner() !== ownerKey) return
      const code = (error as { code?: string } | null)?.code
      const detail = error instanceof Error ? error.message : String(error)
      options.addMessage({
        id: generateId(),
        type: 'error',
        content: code === 'session_state_save_failed'
          ? strings.pauseSaveFailed
          : `${strings.pauseFailed}: ${detail}`,
        timestamp: new Date().toISOString(),
      })
    }
  }, [
    options.currentSession, options.pauseAnalysis, options.language,
    options.addMessage,
  ])

  const handleResume = useCallback(async () => {
    const session = options.currentSession
    const ownerKey = chatOwnerKey(session?.id, session?.restoreBranchId)
    if (!session || !ownerKey || activeOwner() !== ownerKey) return
    if (blockForwardResume()) return
    try {
      if (activeOwner() !== ownerKey) return
      await options.resumeAnalysis()
      if (activeOwner() === ownerKey && !options.wsConnected) {
        setTimeout(() => {
          if (activeOwner() === ownerKey) options.wsConnect?.()
        }, 100)
      }
    } catch (error) {
      console.error('Failed to resume:', error)
    }
  }, [options.currentSession, options.resumeAnalysis, options.wsConnected, options.wsConnect, blockForwardResume])

  const handleRerun = useCallback(async () => {
    const session = options.currentSession
    const ownerKey = chatOwnerKey(session?.id, session?.restoreBranchId)
    if (!session || !ownerKey || activeOwner() !== ownerKey) return
    try {
      await apiFetch(`/session/${session.id}/run`, { method: 'POST' })
      if (activeOwner() !== ownerKey) return
      useAppStore.getState().setRuntimeRestoreStatus('complete')
      useAppStore.getState().setRuntimeRestoreWarning(null)
      useAppStore.getState().updateSession({ status: 'running' })
      if (activeOwner() === ownerKey && !options.wsConnected) {
        setTimeout(() => {
          if (activeOwner() === ownerKey) options.wsConnect?.()
        }, 100)
      }
    } catch (error) {
      console.error('Failed to re-run analysis:', error)
      if (activeOwner() === ownerKey) {
        options.addMessage({
          id: generateId(), type: 'error',
          content: `Failed to re-run analysis: ${error instanceof Error ? error.message : String(error)}`,
          timestamp: new Date().toISOString(),
        })
      }
    }
  }, [options.currentSession, options.wsConnected, options.wsConnect, options.addMessage])

  const handleStop = useCallback(async (action: 'immediate' | 'summarize') => {
    const session = options.currentSession
    const ownerKey = chatOwnerKey(session?.id, session?.restoreBranchId)
    if (!session || !ownerKey || activeOwner() !== ownerKey) return
    options.setStopping(true)
    try {
      await options.stopAnalysis(action)
      if (activeOwner() === ownerKey) {
        options.setShowStopDialog(false)
        options.setShowFeedbackDialog(false)
      }
    } catch (error) {
      console.error('Failed to stop:', error)
      const detail = error instanceof Error ? error.message : String(error)
      if (activeOwner() === ownerKey) {
        options.addMessage({
          id: generateId(),
          type: 'error',
          content: options.language === 'zh'
            ? `停止分析失败：${detail}`
            : `Failed to stop analysis: ${detail}`,
          timestamp: new Date().toISOString(),
        })
      }
    } finally {
      if (activeOwner() === ownerKey) options.setStopping(false)
    }
  }, [
    options.currentSession,
    options.stopAnalysis,
    options.setShowStopDialog,
    options.setShowFeedbackDialog,
    options.setStopping,
    options.addMessage,
    options.language,
  ])

  return { blockForwardResume, handleDialogSend, handleDialogSkip, handlePause, handleResume, handleRerun, handleStop }
}
