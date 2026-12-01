import { act, renderHook } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import { useAppStore } from '../../stores/appStore'
import { defaultAgentSettings } from '../../utils/lastAgentSettings'
import { usePromptsController } from './usePromptsController'

const { apiFetchMock } = vi.hoisted(() => ({
  apiFetchMock: vi.fn(),
}))

vi.mock('../../hooks/useApi', () => ({
  apiFetch: apiFetchMock,
  applyStoreUpdates: vi.fn(),
}))

vi.mock('../../utils/transformLoadResponse', () => ({
  transformAgentSettings: vi.fn(() => ({})),
}))

function requestBody(callIndex: number): Record<string, unknown> {
  const settingsCalls = apiFetchMock.mock.calls.filter(([endpoint]) => (
    String(endpoint).includes('/agent-settings')
  ))
  const options = settingsCalls[callIndex][1] as RequestInit
  return JSON.parse(String(options.body)) as Record<string, unknown>
}

describe('per-agent context-window save semantics', () => {
  beforeEach(() => {
    vi.clearAllMocks()
    localStorage.clear()
    apiFetchMock.mockResolvedValue(defaultAgentSettings('en'))
    useAppStore.setState({
      currentSession: { id: 'context-session' } as never,
      agentServerConfigs: {
        pi: {
          llmBaseUrl: '',
          apiKey: '',
          contextWindow: 128000,
          effectiveContextWindow: 128000,
        },
      },
    })
  })

  it('distinguishes an untouched override, an integer update, and an explicit reset', async () => {
    const { result } = renderHook(() => usePromptsController())

    await act(async () => {
      await result.current?.handleSave()
    })
    expect(requestBody(0)).not.toHaveProperty('context_window')

    act(() => {
      result.current?.setEditedContextWindow(96000)
      result.current?.setContextWindowTouched(true)
    })
    await act(async () => {
      await result.current?.handleSave()
    })
    expect(requestBody(1).context_window).toBe(96000)

    act(() => {
      result.current?.setEditedContextWindow(undefined)
      result.current?.setContextWindowTouched(true)
    })
    await act(async () => {
      await result.current?.handleSave()
    })
    expect(requestBody(2).context_window).toBeNull()
  })

  it('keeps an inherited gateway omitted when only the Agent key is edited', async () => {
    useAppStore.setState({
      currentSession: { id: 'admin-session' } as never,
      apiConfig: {
        apiKey: '',
        llmBaseUrl: 'https://gateway.example.test/v1',
        proxyUrl: '',
      },
      agentServerConfigs: {
        pi: {
          llmBaseUrl: 'https://gateway.example.test/v1',
          apiKey: '',
          contextWindow: 128000,
          effectiveContextWindow: 128000,
        },
      },
    })
    const { result } = renderHook(() => usePromptsController())

    act(() => {
      result.current?.setEditedApiKey('sk-fixed-agent-key')
    })
    await act(async () => {
      await result.current?.handleSave()
    })

    const body = requestBody(0)
    expect(body.api_key).toBe('sk-fixed-agent-key')
    expect(body).not.toHaveProperty('llm_base_url')
  })

  it('keeps model and key edits when the next save only changes context', async () => {
    const { result } = renderHook(() => usePromptsController())

    act(() => {
      result.current?.setEditedModel('agent-model')
      result.current?.setEditedApiKey('sk-fixed-second-key')
    })
    await act(async () => {
      await result.current?.handleSave()
    })
    expect(requestBody(0)).toMatchObject({
      model: 'agent-model',
      api_key: 'sk-fixed-second-key',
    })

    act(() => {
      result.current?.setEditedContextWindow(96000)
      result.current?.setContextWindowTouched(true)
    })
    await act(async () => {
      await result.current?.handleSave()
    })

    const second = requestBody(1)
    expect(second.context_window).toBe(96000)
    expect(second).not.toHaveProperty('api_key')
    expect(second).not.toHaveProperty('llm_base_url')
  })

  it('reports a default-save failure without caching the new defaults locally', async () => {
    const response = {
      ...defaultAgentSettings('en'),
      default_settings_saved: false,
    }
    apiFetchMock.mockResolvedValue(response)
    useAppStore.setState({
      authUser: { id: 'user-1', username: 'tester', role: 'user', status: 'active' },
      language: 'en',
    })
    const { result } = renderHook(() => usePromptsController())

    await act(async () => {
      await result.current?.handleSave()
    })

    expect(result.current?.saveError).toBe(
      'Session settings were saved, but defaults for new analyses could not be saved. Please try again.',
    )
    expect(localStorage.getItem('scai-last-agent-settings:user-1')).toBeNull()
  })
})
