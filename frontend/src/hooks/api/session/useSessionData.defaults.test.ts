import { act, renderHook } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import { useAppStore } from '../../../stores/appStore'
import {
  defaultAgentSettings,
  loadLastAgentSettings,
  saveLastAgentSettings,
} from '../../../utils/lastAgentSettings'
import { useSessionData } from './useSessionData'

const { apiFetchMock } = vi.hoisted(() => ({ apiFetchMock: vi.fn() }))

vi.mock('../client', () => ({ apiFetch: apiFetchMock }))

describe('new-session Agent defaults', () => {
  beforeEach(() => {
    vi.clearAllMocks()
    localStorage.clear()
    useAppStore.setState({
      authUser: {
        id: 'user-1', username: 'tester', role: 'user', status: 'active',
      },
      language: 'en',
    })
  })

  it('marks a newly added indicator as manual immediately', async () => {
    useAppStore.setState({ currentSession: {
      id: 'session', name: 'Study', status: 'pending', currentRound: 0,
      createdAt: '', instruction: '', treatmentGroups: [], dataFiles: [],
      biochemistryIndicators: [], roundResults: [],
    } })
    apiFetchMock.mockResolvedValue({ success: true, data: { indicator_id: 'manual' } })
    const store = {
      ...useAppStore.getState(),
      setLoading: vi.fn(),
      setError: vi.fn(),
    }
    const { result } = renderHook(() => useSessionData(store))
    await act(async () => { await result.current.addIndicator('Measured value', 5, 'g') })
    expect(useAppStore.getState().currentSession?.biochemistryIndicators).toEqual([
      expect.objectContaining({ id: 'manual', indicator: 'Measured value', origin: 'manual' }),
    ])
  })

  it('copies the per-user nonsecret snapshot into the start request', async () => {
    const settings = defaultAgentSettings('en')
    settings.models.pi = 'saved-model'
    settings.agent_server_configs.pi = {
      llm_base_url: 'http://localhost:8000/v1',
      api_key: 'must-not-reach-session-start',
    }
    saveLastAgentSettings('user-1', settings)
    apiFetchMock.mockResolvedValue({
      success: true,
      session_id: 'new-session',
      data: { name: 'New Session' },
    })
    const store = {
      currentSession: null,
      setCurrentSession: vi.fn(),
      clearMessages: vi.fn(),
      setLoading: vi.fn(),
      setError: vi.fn(),
    }
    const { result } = renderHook(() => useSessionData(store))

    await act(async () => {
      await result.current.createSession('Analyze this')
    })

    const request = apiFetchMock.mock.calls[0][1] as RequestInit
    const body = JSON.parse(String(request.body))
    expect(body.agent_settings.models.pi).toBe('saved-model')
    expect(body.agent_settings.agent_server_configs.pi).toEqual({
      llm_base_url: 'http://localhost:8000/v1',
    })
    expect(JSON.stringify(body)).not.toContain('must-not-reach-session-start')
  })

  it('lets a current trimmed PubMed email override the saved default for this request only', async () => {
    const settings = defaultAgentSettings('en')
    settings.literature_config.pubmed_email = 'saved@example.test'
    saveLastAgentSettings('user-1', settings)
    useAppStore.setState({ pubmedEmail: '  current@example.test  ' })
    apiFetchMock.mockResolvedValue({
      success: true,
      session_id: 'new-session',
      data: { name: 'New Session' },
    })
    const store = {
      currentSession: null,
      setCurrentSession: vi.fn(),
      clearMessages: vi.fn(),
      setLoading: vi.fn(),
      setError: vi.fn(),
    }
    const { result } = renderHook(() => useSessionData(store))

    await act(async () => {
      await result.current.createSession('Analyze this')
    })

    const request = apiFetchMock.mock.calls[0][1] as RequestInit
    const body = JSON.parse(String(request.body))
    expect(body.agent_settings.literature_config.pubmed_email).toBe(
      'current@example.test',
    )
    // The saved snapshot remains the fallback for a later blank request.
    expect(
      loadLastAgentSettings('user-1')?.settings.literature_config.pubmed_email,
    ).toBe('saved@example.test')
  })

  it('falls back to the saved PubMed email when the current field is blank', async () => {
    const settings = defaultAgentSettings('en')
    settings.literature_config.pubmed_email = 'saved@example.test'
    saveLastAgentSettings('user-1', settings)
    useAppStore.setState({ pubmedEmail: '   ' })
    apiFetchMock.mockResolvedValue({
      success: true,
      session_id: 'new-session',
      data: { name: 'New Session' },
    })
    const store = {
      currentSession: null,
      setCurrentSession: vi.fn(),
      clearMessages: vi.fn(),
      setLoading: vi.fn(),
      setError: vi.fn(),
    }
    const { result } = renderHook(() => useSessionData(store))

    await act(async () => {
      await result.current.createSession('Analyze this')
    })

    const request = apiFetchMock.mock.calls[0][1] as RequestInit
    const body = JSON.parse(String(request.body))
    expect(body.agent_settings.literature_config.pubmed_email).toBe(
      'saved@example.test',
    )
  })

  it('lets the backend supply effective defaults when no browser snapshot exists', async () => {
    useAppStore.setState({ pubmedEmail: 'configured@example.test' })
    apiFetchMock.mockResolvedValue({
      success: true,
      session_id: 'new-session',
      data: { name: 'New Session' },
    })
    const store = {
      currentSession: null,
      setCurrentSession: vi.fn(),
      clearMessages: vi.fn(),
      setLoading: vi.fn(),
      setError: vi.fn(),
    }
    const { result } = renderHook(() => useSessionData(store))

    await act(async () => {
      await result.current.createSession('Analyze this')
    })

    const request = apiFetchMock.mock.calls[0][1] as RequestInit
    const body = JSON.parse(String(request.body))
    expect(body.agent_settings).toEqual({
      literature_config: { pubmed_email: 'configured@example.test' },
    })
    expect(body.agent_settings).not.toHaveProperty('models')
    expect(body.agent_settings).not.toHaveProperty('vision_settings')
  })
})

describe('independent reviewer session ownership', () => {
  const session = (id: string) => ({
    id, name: id, status: 'pending' as const, currentRound: 0,
    createdAt: '', instruction: '', treatmentGroups: [], dataFiles: [],
    biochemistryIndicators: [], roundResults: [], restoreBranchId: 'main',
  })
  beforeEach(() => {
    vi.clearAllMocks()
    localStorage.clear()
    useAppStore.setState({ currentSession: session('A'), independentReviewerEnabled: false })
  })

  it('persists the submitted reviewer choice in the single creation request', async () => {
    let complete!: (value: unknown) => void
    apiFetchMock.mockImplementation(() => new Promise(resolve => { complete = resolve }))
    useAppStore.setState({ independentReviewerEnabled: true })
    const store = { ...useAppStore.getState(), setLoading: vi.fn(), setError: vi.fn() }
    const { result } = renderHook(() => useSessionData(store))
    let pending!: Promise<unknown>
    act(() => { pending = result.current.createSession('Study') })
    const body = JSON.parse(String(apiFetchMock.mock.calls[0][1].body))
    expect(body.independent_reviewer_enabled).toBe(true)
    useAppStore.setState({ independentReviewerEnabled: false })
    await act(async () => {
      complete({ success: true, session_id: 'created', data: { name: 'Created' } })
      await pending
    })
    expect(apiFetchMock).toHaveBeenCalledTimes(1)
    expect(useAppStore.getState().currentSession?.id).toBe('created')
    expect(useAppStore.getState().independentReviewerEnabled).toBe(true)
  })

  it('ignores an update response after switching to another session', async () => {
    let complete!: (value: unknown) => void
    apiFetchMock.mockImplementation(() => new Promise(resolve => { complete = resolve }))
    const store = { ...useAppStore.getState(), setLoading: vi.fn(), setError: vi.fn() }
    const { result } = renderHook(() => useSessionData(store))
    let pending!: Promise<void>
    act(() => { pending = result.current.updateIndependentReviewer(true) })
    useAppStore.setState({ currentSession: session('B'), independentReviewerEnabled: false })
    await act(async () => { complete({ success: true }); await pending })
    expect(useAppStore.getState().currentSession?.id).toBe('B')
    expect(useAppStore.getState().independentReviewerEnabled).toBe(false)
  })

  it('retains the previous setting and exposes a failed write', async () => {
    apiFetchMock.mockRejectedValue(new Error('Save refused'))
    const store = { ...useAppStore.getState(), setLoading: vi.fn(), setError: vi.fn() }
    const { result } = renderHook(() => useSessionData(store))
    await act(async () => {
      await expect(result.current.updateIndependentReviewer(true)).rejects.toThrow('Save refused')
    })
    expect(useAppStore.getState().independentReviewerEnabled).toBe(false)
    expect(store.setError).toHaveBeenCalledWith('Save refused')
    expect(apiFetchMock).toHaveBeenCalledTimes(1)
  })
})
