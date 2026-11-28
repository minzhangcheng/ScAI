import { useEffect, useRef, useState } from 'react'
import { BookOpen, Code2, Eye, FlaskConical, Microscope, Palette, Users, Wrench } from 'lucide-react'

import { apiFetch, applyStoreUpdates } from '../../hooks/useApi'
import { getDefaultPrompts, useTranslation } from '../../i18n/translations'
import {
  DEFAULT_MODELS, DEFAULT_TEMPERATURES, DEFAULT_VISION_SETTINGS, useAppStore,
  type AgentType,
} from '../../stores/appStore'
import { buildLiteratureConfigPayload, resolveDeepResearchServerConfig } from '../../utils/literatureConfig'
import {
  agentSettingsFromStore,
  loadLastAgentSettings,
  mergeSavedAgentSetting,
  saveLastAgentSettings,
  type AgentDefaultSecretsResponse,
} from '../../utils/lastAgentSettings'
import { transformAgentSettings } from '../../utils/transformLoadResponse'
import type { AgentSettingsResponse } from '../../types'

const colorStyles: Record<string, {
  bgSelected: string
  borderSelected: string
  bgIcon: string
  bgIconSelected: string
  textIcon: string
  textIconSelected: string
}> = {
  violet: {
    bgSelected: 'bg-violet-50 dark:bg-violet-950/40',
    borderSelected: 'border-violet-200 dark:border-violet-800',
    bgIcon: 'bg-slate-100 dark:bg-slate-800',
    bgIconSelected: 'bg-violet-100 dark:bg-violet-900/60',
    textIcon: 'text-slate-500 dark:text-slate-400',
    textIconSelected: 'text-violet-600 dark:text-violet-400'
  },
  red: {
    bgSelected: 'bg-red-50 dark:bg-red-950/40',
    borderSelected: 'border-red-200 dark:border-red-800',
    bgIcon: 'bg-slate-100 dark:bg-slate-800',
    bgIconSelected: 'bg-red-100 dark:bg-red-900/60',
    textIcon: 'text-slate-500 dark:text-slate-400',
    textIconSelected: 'text-red-600 dark:text-red-400'
  },
  green: {
    bgSelected: 'bg-green-50 dark:bg-green-950/40',
    borderSelected: 'border-green-200 dark:border-green-800',
    bgIcon: 'bg-slate-100 dark:bg-slate-800',
    bgIconSelected: 'bg-green-100 dark:bg-green-900/60',
    textIcon: 'text-slate-500 dark:text-slate-400',
    textIconSelected: 'text-green-600 dark:text-green-400'
  },
  amber: {
    bgSelected: 'bg-amber-50 dark:bg-amber-950/40',
    borderSelected: 'border-amber-200 dark:border-amber-800',
    bgIcon: 'bg-slate-100 dark:bg-slate-800',
    bgIconSelected: 'bg-amber-100 dark:bg-amber-900/60',
    textIcon: 'text-slate-500 dark:text-slate-400',
    textIconSelected: 'text-amber-600 dark:text-amber-400'
  },
  blue: {
    bgSelected: 'bg-blue-50 dark:bg-blue-950/40',
    borderSelected: 'border-blue-200 dark:border-blue-800',
    bgIcon: 'bg-slate-100 dark:bg-slate-800',
    bgIconSelected: 'bg-blue-100 dark:bg-blue-900/60',
    textIcon: 'text-slate-500 dark:text-slate-400',
    textIconSelected: 'text-blue-600 dark:text-blue-400'
  },
  pink: {
    bgSelected: 'bg-pink-50 dark:bg-pink-950/40',
    borderSelected: 'border-pink-200 dark:border-pink-800',
    bgIcon: 'bg-slate-100 dark:bg-slate-800',
    bgIconSelected: 'bg-pink-100 dark:bg-pink-900/60',
    textIcon: 'text-slate-500 dark:text-slate-400',
    textIconSelected: 'text-pink-600 dark:text-pink-400'
  },
  cyan: {
    bgSelected: 'bg-cyan-50 dark:bg-cyan-950/40',
    borderSelected: 'border-cyan-200 dark:border-cyan-800',
    bgIcon: 'bg-slate-100 dark:bg-slate-800',
    bgIconSelected: 'bg-cyan-100 dark:bg-cyan-900/60',
    textIcon: 'text-slate-500 dark:text-slate-400',
    textIconSelected: 'text-cyan-600 dark:text-cyan-400'
  },
  teal: {
    bgSelected: 'bg-teal-50 dark:bg-teal-950/40',
    borderSelected: 'border-teal-200 dark:border-teal-800',
    bgIcon: 'bg-slate-100 dark:bg-slate-800',
    bgIconSelected: 'bg-teal-100 dark:bg-teal-900/60',
    textIcon: 'text-slate-500 dark:text-slate-400',
    textIconSelected: 'text-teal-600 dark:text-teal-400'
  }
}

async function loadPreviousAgentDefaults(userId?: string): Promise<AgentSettingsResponse> {
  const storedDefaults = userId
    ? loadLastAgentSettings(userId)?.settings
    : undefined
  return storedDefaults ?? apiFetch<AgentSettingsResponse>('/user/agent-default-settings')
}

async function saveAgentDefaultSecrets(
  agent: AgentType,
  apiKey: string,
  deepResearchApiKey: string,
  googleApiKey: string,
) {
  await apiFetch<AgentDefaultSecretsResponse>('/user/agent-default-secrets', {
    method: 'POST',
    body: JSON.stringify({
      agent,
      api_key: apiKey,
      ...(agent === 'literature'
        ? { deep_research_api_key: deepResearchApiKey, google_api_key: googleApiKey }
        : {}),
    }),
  })
}

function defaultSaveError(language: string) {
  return language === 'zh'
    ? '会话设置已保存，但新建分析的默认设置保存失败，请重试。'
    : 'Session settings were saved, but defaults for new analyses could not be saved. Please try again.'
}

type DraftField =
  | 'prompt' | 'model' | 'temperature' | 'llmBaseUrl' | 'apiKey' | 'visionEnabled'

interface AgentDraft {
  prompt: string
  model: string
  temperature: number
  llmBaseUrl: string
  apiKey: string
  contextWindow?: number
  contextWindowTouched: boolean
  visionEnabled: boolean
  dirty: Record<DraftField, boolean>
  /** Increments on every user edit, so a late response cannot clobber it. */
  version: number
}

function emptyDirty(): Record<DraftField, boolean> {
  return {
    prompt: false,
    model: false,
    temperature: false,
    llmBaseUrl: false,
    apiKey: false,
    visionEnabled: false,
  }
}

export function usePromptsController() {
  const {
    currentSession, language, apiConfig, authUser,
    prompts, setPrompt,
    models, setModel,
    temperatures, setTemperature,
    agentServerConfigs, setAgentServerConfig,
    agentVisionSettings, setAgentVisionSetting,
    literatureMode, setLiteratureMode,
    deepResearchModel, setDeepResearchModel,
    deepResearchLlmBaseUrl, setDeepResearchLlmBaseUrl,
    deepResearchApiKey, setDeepResearchApiKey,
    googleApiKey, setGoogleApiKey,
    literatureMaxSearchRounds, setLiteratureMaxSearchRounds,
  } = useAppStore()
  const resolvedDeepResearch = resolveDeepResearchServerConfig({
    deepResearchLlmBaseUrl,
    deepResearchApiKey,
    apiConfig,
  })
  const llmModifyPending = useAppStore(s => s.llmModifyPending)
  const llmFailureInfo = useAppStore(s => s.llmFailureInfo)
  const { t } = useTranslation(language)
  const defaultPrompts = getDefaultPrompts(language)
  const [selectedAgent, setSelectedAgent] = useState<AgentType>('pi')
  const [editedPrompt, setEditedPrompt] = useState(prompts[selectedAgent] ?? defaultPrompts[selectedAgent] ?? '')
  const [editedModel, setEditedModel] = useState(models[selectedAgent] ?? DEFAULT_MODELS[selectedAgent] ?? '')
  const [editedTemperature, setEditedTemperature] = useState(temperatures[selectedAgent] ?? DEFAULT_TEMPERATURES[selectedAgent] ?? 0.5)
  const [editedLlmBaseUrl, setEditedLlmBaseUrl] = useState(agentServerConfigs[selectedAgent]?.llmBaseUrl || apiConfig.llmBaseUrl)
  const [editedApiKey, setEditedApiKey] = useState(agentServerConfigs[selectedAgent]?.apiKey || apiConfig.apiKey)
  const [editedContextWindow, setEditedContextWindow] = useState<number | undefined>(
    agentServerConfigs[selectedAgent]?.contextWindow,
  )
  const [contextWindowTouched, setContextWindowTouched] = useState(false)
  const [editedVisionEnabled, setEditedVisionEnabled] = useState(agentVisionSettings[selectedAgent] ?? DEFAULT_VISION_SETTINGS[selectedAgent] ?? true)
  const [showAgentApiKey, setShowAgentApiKey] = useState(false)
  const [showGoogleKey, setShowGoogleKey] = useState(false)
  const [showDeepResearchApiKey, setShowDeepResearchApiKey] = useState(false)
  const [serverExpanded, setServerExpanded] = useState(false)
  const [saving, setSaving] = useState(false)
  const [saved, setSaved] = useState(false)
  const [saveError, setSaveError] = useState<string | null>(null)
  const savedTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null)

  const sessionKey = currentSession?.id ?? 'new'
  const selectedDraftKey = `${sessionKey}:${selectedAgent}`
  const draftsRef = useRef<Map<string, AgentDraft>>(new Map())
  const selectedDraftKeyRef = useRef(selectedDraftKey)
  selectedDraftKeyRef.current = selectedDraftKey

  const draftFromStore = (agent: AgentType): AgentDraft => ({
    prompt: prompts[agent] ?? defaultPrompts[agent] ?? '',
    model: models[agent] ?? DEFAULT_MODELS[agent] ?? '',
    temperature: temperatures[agent] ?? DEFAULT_TEMPERATURES[agent] ?? 0.5,
    llmBaseUrl: agentServerConfigs[agent]?.llmBaseUrl || apiConfig.llmBaseUrl,
    apiKey: agentServerConfigs[agent]?.apiKey || apiConfig.apiKey,
    contextWindow: agentServerConfigs[agent]?.contextWindow,
    contextWindowTouched: false,
    visionEnabled: agentVisionSettings[agent] ?? DEFAULT_VISION_SETTINGS[agent] ?? true,
    dirty: emptyDirty(),
    version: 0,
  })

  const ensureDraft = (key: string, agent: AgentType): AgentDraft => {
    let draft = draftsRef.current.get(key)
    if (!draft) {
      draft = draftFromStore(agent)
      draftsRef.current.set(key, draft)
    }
    return draft
  }

  // Clean up timer on unmount
  useEffect(() => {
    return () => {
      if (savedTimerRef.current) clearTimeout(savedTimerRef.current)
    }
  }, [])

  // Load the draft that belongs to this exact session + Agent pair.  Drafts
  // are kept per pair so switching away and back does not discard unsaved
  // edits, and a response for another Agent can never land in this one.
  useEffect(() => {
    const draft = ensureDraft(selectedDraftKey, selectedAgent)
    setEditedPrompt(draft.prompt)
    setEditedModel(draft.model)
    setEditedTemperature(draft.temperature)
    setEditedLlmBaseUrl(draft.llmBaseUrl)
    setEditedApiKey(draft.apiKey)
    setEditedContextWindow(draft.contextWindow)
    setContextWindowTouched(draft.contextWindowTouched)
    setEditedVisionEnabled(draft.visionEnabled)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [selectedDraftKey, selectedAgent])

  // Store updates only fill fields the user has not edited.  In particular a
  // context-window refresh must not roll back a model or key the user typed
  // while the request was in flight.
  useEffect(() => {
    const draft = ensureDraft(selectedDraftKey, selectedAgent)
    if (!draft.dirty.prompt) {
      draft.prompt = prompts[selectedAgent] ?? defaultPrompts[selectedAgent] ?? ''
    }
    if (!draft.dirty.model) {
      draft.model = models[selectedAgent] ?? DEFAULT_MODELS[selectedAgent] ?? ''
    }
    if (!draft.dirty.temperature) {
      draft.temperature = temperatures[selectedAgent] ?? DEFAULT_TEMPERATURES[selectedAgent] ?? 0.5
    }
    if (!draft.dirty.llmBaseUrl) {
      draft.llmBaseUrl = agentServerConfigs[selectedAgent]?.llmBaseUrl || apiConfig.llmBaseUrl
    }
    if (!draft.dirty.apiKey) {
      draft.apiKey = agentServerConfigs[selectedAgent]?.apiKey || apiConfig.apiKey
    }
    if (!draft.dirty.visionEnabled) {
      draft.visionEnabled = agentVisionSettings[selectedAgent] ?? DEFAULT_VISION_SETTINGS[selectedAgent] ?? true
    }
    if (!draft.contextWindowTouched) {
      draft.contextWindow = agentServerConfigs[selectedAgent]?.contextWindow
    }
    if (selectedDraftKeyRef.current === selectedDraftKey) {
      setEditedPrompt(draft.prompt)
      setEditedModel(draft.model)
      setEditedTemperature(draft.temperature)
      setEditedLlmBaseUrl(draft.llmBaseUrl)
      setEditedApiKey(draft.apiKey)
      setEditedVisionEnabled(draft.visionEnabled)
      if (!draft.contextWindowTouched) {
        setEditedContextWindow(draft.contextWindow)
      }
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [
    selectedDraftKey, selectedAgent, prompts, models, temperatures, defaultPrompts,
    agentServerConfigs, apiConfig, agentVisionSettings,
  ])

  const markDraft = <K extends DraftField>(field: K, value: AgentDraft[K]) => {
    const draft = ensureDraft(selectedDraftKeyRef.current, selectedAgent)
    ;(draft as unknown as Record<DraftField, unknown>)[field] = value
    draft.dirty[field] = true
    draft.version += 1
  }

  const trackedSetPrompt = (value: string) => {
    markDraft('prompt', value)
    setEditedPrompt(value)
  }
  const trackedSetModel = (value: string) => {
    markDraft('model', value)
    setEditedModel(value)
  }
  const trackedSetTemperature = (value: number) => {
    markDraft('temperature', value)
    setEditedTemperature(value)
  }
  const trackedSetLlmBaseUrl = (value: string) => {
    markDraft('llmBaseUrl', value)
    setEditedLlmBaseUrl(value)
  }
  const trackedSetApiKey = (value: string) => {
    markDraft('apiKey', value)
    setEditedApiKey(value)
  }
  const trackedSetVisionEnabled = (value: boolean) => {
    markDraft('visionEnabled', value)
    setEditedVisionEnabled(value)
  }
  const trackedSetContextWindow = (value: number | undefined) => {
    const draft = ensureDraft(selectedDraftKeyRef.current, selectedAgent)
    draft.contextWindow = value
    draft.version += 1
    setEditedContextWindow(value)
  }
  const trackedSetContextWindowTouched = (value: boolean) => {
    const draft = ensureDraft(selectedDraftKeyRef.current, selectedAgent)
    draft.contextWindowTouched = value
    draft.version += 1
    setContextWindowTouched(value)
  }

  const agentConfig: {
    id: AgentType
    name: string
    description: string
    icon: typeof Users
    color: string
  }[] = [
    {
      id: 'pi',
      name: t('piAgent'),
      description: t('piAgentDesc'),
      icon: Users,
      color: 'violet'
    },
    {
      id: 'pathology',
      name: t('pathologyAgent'),
      description: t('pathologyAgentDesc'),
      icon: Microscope,
      color: 'red'
    },
    {
      id: 'bioinformatics',
      name: t('bioinformaticsAgent'),
      description: t('bioinformaticsAgentDesc'),
      icon: Code2,
      color: 'green'
    },
    {
      id: 'biochemistry',
      name: t('biochemistryAgent'),
      description: t('biochemistryAgentDesc'),
      icon: FlaskConical,
      color: 'amber'
    },
    {
      id: 'literature',
      name: t('literatureAgent'),
      description: t('literatureAgentDesc'),
      icon: BookOpen,
      color: 'blue'
    },
    {
      id: 'painter',
      name: t('painterAgent'),
      description: t('painterAgentDesc'),
      icon: Palette,
      color: 'pink'
    },
    {
      id: 'supervisor',
      name: t('supervisorAgent'),
      description: t('supervisorAgentDesc'),
      icon: Eye,
      color: 'cyan'
    },
    {
      id: 'technique',
      name: t('techniqueAgent'),
      description: t('techniqueAgentDesc'),
      icon: Wrench,
      color: 'teal'
    },
  ]

  // Auto-select the agent that had the LLM failure when modify is pending
  useEffect(() => {
    if (llmModifyPending && llmFailureInfo) {
      const agentMap: Record<string, AgentType> = {
        pi: 'pi',
        pathology: 'pathology',
        bioinformatics: 'bioinformatics',
        biochemistry: 'biochemistry',
        literature: 'literature',
      }
      const agentType = agentMap[llmFailureInfo.agent]
      if (agentType) {
        handleSelectAgent(agentType)
      }
    }
  }, [llmModifyPending, llmFailureInfo])

  const handleSelectAgent = (agentId: AgentType) => {
    const nextKey = `${sessionKey}:${agentId}`
    const draft = ensureDraft(nextKey, agentId)
    selectedDraftKeyRef.current = nextKey
    setSelectedAgent(agentId)
    setEditedPrompt(draft.prompt)
    setEditedModel(draft.model)
    setEditedTemperature(draft.temperature)
    setEditedLlmBaseUrl(draft.llmBaseUrl)
    setEditedApiKey(draft.apiKey)
    setEditedContextWindow(draft.contextWindow)
    setContextWindowTouched(draft.contextWindowTouched)
    setEditedVisionEnabled(draft.visionEnabled)
    setServerExpanded(false)
    setSaved(false)
  }
  const handleSave = async () => {
    setSaving(true)
    setSaveError(null)
    // Capture the exact session + Agent this save belongs to.  Store updates
    // and the response are routed back to that draft even if the user selects
    // another Agent (or another session) before the request completes.
    const saveSession = currentSession
    const saveAgent = selectedAgent
    const saveKey = `${saveSession?.id ?? 'new'}:${saveAgent}`
    const draft = ensureDraft(saveKey, saveAgent)
    const versionAtStart = draft.version
    const dirtyAtStart = { ...draft.dirty }

    try {
      const rawBaseUrl = draft.dirty.llmBaseUrl
        ? draft.llmBaseUrl
        : (agentServerConfigs[saveAgent]?.llmBaseUrl || '')
      const rawApiKey = draft.dirty.apiKey
        ? draft.apiKey
        : (agentServerConfigs[saveAgent]?.apiKey || '')
      const serverConfig = {
        // A value identical to the installation default is inheritance, not a
        // per-agent override; storing it would pin the agent to today's value.
        llmBaseUrl: rawBaseUrl === apiConfig.llmBaseUrl ? '' : rawBaseUrl,
        apiKey: rawApiKey === apiConfig.apiKey ? '' : rawApiKey,
      }

      let savedSettings: AgentSettingsResponse
      if (saveSession) {
        const body: Record<string, unknown> = {
          agent: saveAgent,
          prompt: draft.prompt,
          model: draft.model,
          temperature: draft.temperature,
          vision_enabled: draft.visionEnabled,
          save_as_user_default: true,
        }
        // Omitted, replaced, and actively cleared are three different
        // instructions: omitted preserves the stored value, an empty string
        // clears it, and a value replaces it.
        if (draft.dirty.llmBaseUrl) body.llm_base_url = draft.llmBaseUrl
        if (draft.dirty.apiKey) body.api_key = draft.apiKey
        if (draft.contextWindowTouched) {
          body.context_window = draft.contextWindow ?? null
        }
        if (saveAgent === 'literature') {
          body.literature_config = buildLiteratureConfigPayload(useAppStore.getState())
        }
        const response = await apiFetch<AgentSettingsResponse>(
          `/session/${saveSession.id}/agent-settings`,
          { method: 'POST', body: JSON.stringify(body) },
        )
        // A response for a session the user has already left must update that
        // session's draft, not the settings currently on screen.
        if (useAppStore.getState().currentSession?.id === saveSession.id) {
          applyStoreUpdates(transformAgentSettings(response))
        }
        if (response.default_settings_saved === false) {
          if (draft.version === versionAtStart) {
            draft.contextWindowTouched = false
            if (selectedDraftKeyRef.current === saveKey) setContextWindowTouched(false)
          }
          setSaveError(defaultSaveError(language))
          return
        }
        const previousDefaults = await loadPreviousAgentDefaults(authUser?.id)
        savedSettings = mergeSavedAgentSetting(previousDefaults, response, saveAgent)
      } else {
        setPrompt(saveAgent, draft.prompt)
        setModel(saveAgent, draft.model)
        setTemperature(saveAgent, draft.temperature)
        const storedContextWindow = draft.contextWindowTouched
          ? draft.contextWindow
          : draft.model !== (models[saveAgent] ?? DEFAULT_MODELS[saveAgent] ?? '') ? undefined : agentServerConfigs[saveAgent]?.contextWindow
        setAgentServerConfig(saveAgent, {
          ...serverConfig,
          ...(typeof storedContextWindow === 'number'
            ? { contextWindow: storedContextWindow }
            : {}),
        })
        setAgentVisionSetting(saveAgent, draft.visionEnabled)
        savedSettings = agentSettingsFromStore()
      }
      if (!saveSession) {
        await saveAgentDefaultSecrets(
          saveAgent,
          serverConfig.apiKey,
          deepResearchApiKey,
          googleApiKey,
        )
      }
      if (authUser) {
        saveLastAgentSettings(authUser.id, savedSettings)
      }

      // Fold the authoritative response into the captured draft, but keep any
      // edit the user made while the request was in flight.
      if (draft.version === versionAtStart) {
        const savedPayload = savedSettings as unknown as {
          models?: Record<string, string>
          agent_server_configs?: Record<string, { llm_base_url?: string; api_key?: string }>
        }
        if (savedPayload.models && !dirtyAtStart.model) {
          draft.model = savedPayload.models[saveAgent] ?? draft.model
        }
        const savedServer = savedPayload.agent_server_configs?.[saveAgent]
        if (savedServer && !dirtyAtStart.llmBaseUrl && typeof savedServer.llm_base_url === 'string') {
          draft.llmBaseUrl = savedServer.llm_base_url
        }
        if (savedServer && !dirtyAtStart.apiKey && typeof savedServer.api_key === 'string') {
          draft.apiKey = savedServer.api_key
        }
        draft.dirty = emptyDirty()
        draft.contextWindowTouched = false
      }
      if (selectedDraftKeyRef.current === saveKey) {
        setEditedModel(draft.model)
        if (draft.version === versionAtStart) setContextWindowTouched(false)
        setSaved(true)
        if (savedTimerRef.current) clearTimeout(savedTimerRef.current)
        savedTimerRef.current = setTimeout(() => setSaved(false), 2000)
      }
      // If this save was triggered from LLM modify flow, mark it as saved only for the failing agent
      if (useAppStore.getState().llmModifyPending) {
        const failureAgent = useAppStore.getState().llmFailureInfo?.agent
        if (saveAgent === failureAgent) {
          useAppStore.getState().setLlmModifySaved(true)
        }
      }
    } catch (e) {
      console.error('Failed to save prompt:', e)
      setSaveError('Failed to save configuration. Please try again.')
    } finally {
      setSaving(false)
    }
  }

  const handleReset = () => {
    // Get the default prompt for the current language
    const defaults = getDefaultPrompts(language)
    const draft = ensureDraft(selectedDraftKeyRef.current, selectedAgent)
    draft.prompt = defaults[selectedAgent]
    draft.model = DEFAULT_MODELS[selectedAgent]
    draft.temperature = DEFAULT_TEMPERATURES[selectedAgent]
    draft.llmBaseUrl = apiConfig.llmBaseUrl
    draft.apiKey = apiConfig.apiKey
    draft.contextWindow = undefined
    draft.contextWindowTouched = true
    draft.visionEnabled = DEFAULT_VISION_SETTINGS[selectedAgent]
    draft.dirty = {
      prompt: true,
      model: true,
      temperature: true,
      llmBaseUrl: true,
      apiKey: true,
      visionEnabled: true,
    }
    draft.version += 1

    setEditedPrompt(defaults[selectedAgent])
    setPrompt(selectedAgent, defaults[selectedAgent])
    setEditedModel(DEFAULT_MODELS[selectedAgent])
    setModel(selectedAgent, DEFAULT_MODELS[selectedAgent])
    setEditedTemperature(DEFAULT_TEMPERATURES[selectedAgent])
    setTemperature(selectedAgent, DEFAULT_TEMPERATURES[selectedAgent])
    setEditedLlmBaseUrl(apiConfig.llmBaseUrl)
    setEditedApiKey(apiConfig.apiKey)
    setEditedContextWindow(undefined)
    setContextWindowTouched(true)
    setAgentServerConfig(selectedAgent, { llmBaseUrl: '', apiKey: '' })
    setEditedVisionEnabled(DEFAULT_VISION_SETTINGS[selectedAgent])
    setAgentVisionSetting(selectedAgent, DEFAULT_VISION_SETTINGS[selectedAgent])

    // Reset literature config if on literature agent
    if (selectedAgent === 'literature') {
      setLiteratureMode('pubmed_llm')
      setDeepResearchModel('o4-mini-deep-research')
      setLiteratureMaxSearchRounds(20)
    }

    setSaved(false)
  }

  const selectedConfig = agentConfig.find(a => a.id === selectedAgent)
  if (!selectedConfig) {
    console.warn('Selected agent config not found:', selectedAgent)
    return null
  }
  const Icon = selectedConfig.icon
  const selectedStyles = colorStyles[selectedConfig.color] || colorStyles.violet

  return {
    language, t, apiConfig, agentConfig, agentServerConfigs, colorStyles, selectedAgent, handleSelectAgent, selectedConfig, Icon, selectedStyles,
    editedPrompt, setEditedPrompt: trackedSetPrompt, editedModel,
    setEditedModel: trackedSetModel,
    editedTemperature, setEditedTemperature: trackedSetTemperature,
    editedLlmBaseUrl, setEditedLlmBaseUrl: trackedSetLlmBaseUrl,
    editedApiKey, setEditedApiKey: trackedSetApiKey,
    editedVisionEnabled, setEditedVisionEnabled: trackedSetVisionEnabled,
    editedContextWindow, setEditedContextWindow: trackedSetContextWindow,
    contextWindowTouched,
    setContextWindowTouched: trackedSetContextWindowTouched,
    showAgentApiKey, setShowAgentApiKey, showGoogleKey, setShowGoogleKey,
    showDeepResearchApiKey, setShowDeepResearchApiKey, serverExpanded, setServerExpanded,
    saving, saved, saveError, setSaved, handleSave, handleReset,
    literatureMode, setLiteratureMode, deepResearchModel, setDeepResearchModel,
    deepResearchLlmBaseUrl, setDeepResearchLlmBaseUrl, deepResearchApiKey, setDeepResearchApiKey,
    googleApiKey, setGoogleApiKey, literatureMaxSearchRounds, setLiteratureMaxSearchRounds,
    resolvedDeepResearch,
  }
}

export type PromptsController = NonNullable<ReturnType<typeof usePromptsController>>
