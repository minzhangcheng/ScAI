import { useCallback } from 'react'

import { apiFetch, generateId } from '../../../hooks/useApi'
import { useAppStore, type Session } from '../../../stores/appStore'
import { gatePresentationIdentity } from '../../../utils/escalations'
import { chatOwnerKey } from '../../../utils/chatOwnership'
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
  resumeAnalysis: () => Promise<void>
  continueRound: () => Promise<void>
  pauseAnalysis: () => Promise<void>
  stopAnalysis: (action: 'immediate' | 'summarize') => Promise<void>
  wsConnected: boolean
  wsConnect: (() => void) | null
  setShowFeedbackDialog: (show: boolean) => void
  setStopping: (stopping: boolean) => void
  setShowStopDialog: (show: boolean) => void
}

export function useAnalysisPanelLifecycleActions(options: LifecycleActionOptions) {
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

  const handleDialogSend = useCallback(async (message: string, files: UploadedFileWithAgent[]) => {
    const session = options.currentSession
    const ownerKey = chatOwnerKey(session?.id, session?.restoreBranchId)
    if (!session || !ownerKey || activeOwner() !== ownerKey || blockForwardResume()) return
    const uploadedData: Array<{ type: string; filename: string; id?: string }> = []
    const rejected: Array<{ name: string; reason: string }> = []
    for (const { file, targetAgent, groupId, sampleNumber, dataType } of files) {
      if (activeOwner() !== ownerKey) return
      try {
        const formData = new FormData()
        formData.append('file', file)
        let endpoint: string
        const section = targetAgent === 'pathology' ? 'pathology'
          : targetAgent === 'bioinformatics' ? 'sequencing'
          : targetAgent === 'biochemistry' ? 'biochemistry'
          : null
        if (section) {
          formData.append('section', section)
          formData.append('data_type', dataType || (section === 'biochemistry'
            ? (file.type.startsWith('image/') ? 'image' : 'file')
            : 'user_upload'))
          if (groupId) formData.append('group_id', groupId)
          if (sampleNumber != null) formData.append('sample_number', String(sampleNumber))
          endpoint = `/session/${session.id}/upload/data`
        } else {
          endpoint = `/session/${session.id}/upload/file`
        }
        const response = await apiFetch<any>(endpoint, { method: 'POST', body: formData })
        if (response) {
          uploadedData.push({
            type: file.type.startsWith('image/') ? 'image' : 'file',
            filename: file.name,
            id: response.data?.file_id || response.data?.image_id,
          })
        }
      } catch (error) {
        console.error(`Failed to upload ${file.name}:`, error)
        rejected.push({
          name: file.name,
          reason: error instanceof Error ? error.message : String(error),
        })
      }
    }
    if (activeOwner() !== ownerKey) return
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
          ...gatePresentationIdentity(session, 'round_acceptance'),
        }),
      })
      inputAccepted = true
      if (activeOwner() !== ownerKey) return
      options.setShowFeedbackDialog(false)
      const escalationAnswer = typeof response?.data?.escalation_id === 'string'
      // An active workflow consumes this action directly. Only the cold
      // fallback still needs /resume to recreate a workflow owner; a gate
      // escalation answer is already durably acknowledged and must not be
      // turned into a second generic resume.
      if (
        !escalationAnswer
        && !response?.data?.continuation_started
      ) await options.resumeAnalysis()
      if (activeOwner() === ownerKey && !options.wsConnected) {
        setTimeout(() => {
          if (activeOwner() === ownerKey) options.wsConnect?.()
        }, 100)
      }
    } catch (error) {
      console.error('Failed to send input:', error)
      if (activeOwner() === ownerKey) {
        if (!inputAccepted) options.setShowFeedbackDialog(true)
        options.addMessage({
          id: generateId(),
          type: 'error',
          content: `Failed to send input: ${error instanceof Error ? error.message : String(error)}`,
          timestamp: new Date().toISOString(),
        })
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
      await options.continueRound()
      if (activeOwner() === ownerKey && !options.wsConnected) {
        setTimeout(() => {
          if (activeOwner() === ownerKey) options.wsConnect?.()
        }, 100)
      }
    } catch (error) {
      console.error('Failed to continue round:', error)
      if (activeOwner() === ownerKey) {
        options.setShowFeedbackDialog(true)
        options.addMessage({
          id: generateId(),
          type: 'error',
          content: `Failed to continue round: ${error instanceof Error ? error.message : String(error)}`,
          timestamp: new Date().toISOString(),
        })
      }
    }
  }, [
    options.currentSession, options.continueRound, options.wsConnected,
    options.wsConnect, options.setShowFeedbackDialog, options.addMessage,
    options.language, blockForwardResume,
  ])

  const handlePause = useCallback(async () => {
    const session = options.currentSession
    const ownerKey = chatOwnerKey(session?.id, session?.restoreBranchId)
    if (!session || !ownerKey || activeOwner() !== ownerKey) return
    try { await options.pauseAnalysis() } catch (error) { console.error('Failed to pause:', error) }
  }, [options.currentSession, options.pauseAnalysis])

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
