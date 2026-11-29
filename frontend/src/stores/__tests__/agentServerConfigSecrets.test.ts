import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { clearToken, setToken } from '../../utils/authStorage'
import { PERSIST_STORAGE_KEY, PERSIST_VERSION } from '../../constants/storage'
import { migratePersistedState, partialize, useAppStore } from '../appStore'

const AGENTS = [
  'pi',
  'pathology',
  'bioinformatics',
  'biochemistry',
  'literature',
  'painter',
  'supervisor',
  'technique',
] as const

function canaryConfigs() {
  return Object.fromEntries(
    AGENTS.map((agent) => [
      agent,
      {
        llmBaseUrl: `https://${agent}.example.test/v1`,
        apiKey: `agent-secret-${agent}`,
        contextWindow: 128000,
      },
    ]),
  )
}

function seedSecrets() {
  const configs = canaryConfigs()
  useAppStore.setState({
    agentServerConfigs: configs as never,
    apiConfig: {
      ...useAppStore.getState().apiConfig,
      apiKey: 'global-installation-secret',
      proxyUrl: 'http://proxy-user:{{PASSWORD_7ftc1zgs}}@proxy.example:8080',
    },
    deepResearchApiKey: 'deep-research-secret',
    googleApiKey: 'google-secret',
    authReady: false,
    authUser: null,
  })
  return configs
}

function readPersistedState(): Record<string, any> {
  const raw = localStorage.getItem(PERSIST_STORAGE_KEY)
  expect(raw).not.toBeNull()
  return JSON.parse(raw!).state ?? {}
}

function expectNoCanaries(value: unknown) {
  const serialized = JSON.stringify(value)
  for (const agent of AGENTS) {
    expect(serialized).not.toContain(`agent-secret-${agent}`)
  }
  expect(serialized).not.toContain('global-installation-secret')
  expect(serialized).not.toContain('{{PASSWORD_7ftc1zgs}}')
  expect(serialized).not.toContain('deep-research-secret')
  expect(serialized).not.toContain('google-secret')
}

function expectEndpointHints(value: Record<string, any>) {
  for (const agent of AGENTS) {
    expect(value[agent]).toEqual({
      llmBaseUrl: `https://${agent}.example.test/v1`,
      apiKey: '',
      contextWindow: 128000,
    })
  }
}

function writeEnvelope(version: number, state: Record<string, unknown>) {
  localStorage.setItem(
    PERSIST_STORAGE_KEY,
    JSON.stringify({ state, version }),
  )
}

async function expectSignedOutSecretsCleared(action: () => void | Promise<void>) {
  seedSecrets()
  await action()

  const state = useAppStore.getState()
  expect(state.agentServerConfigs).toEqual({})
  expect(state.apiConfig.apiKey).toBe('')
  expect(state.apiConfig.proxyUrl).toBe('')
  expect(state.deepResearchApiKey).toBe('')
  expect(state.googleApiKey).toBe('')
  expectNoCanaries(state)
  expectNoCanaries(readPersistedState())
}

beforeEach(() => {
  vi.restoreAllMocks()
  localStorage.clear()
  clearToken()
  useAppStore.setState({
    agentServerConfigs: {},
    apiConfig: {
      ...useAppStore.getState().apiConfig,
      apiKey: '',
      proxyUrl: '',
    },
    deepResearchApiKey: '',
    googleApiKey: '',
    authReady: false,
    authUser: null,
  })
})

afterEach(() => {
  vi.restoreAllMocks()
  localStorage.clear()
  clearToken()
})

describe('agent server credential persistence boundaries', () => {
  it('scrubs every per-agent key at partialize and localStorage write', () => {
    const configs = seedSecrets()
    const persisted = partialize({
      ...useAppStore.getState(),
      agentServerConfigs: configs,
    } as any) as any

    expectNoCanaries(persisted)
    expectEndpointHints(persisted.agentServerConfigs)

    expectNoCanaries(readPersistedState())
    expectEndpointHints(readPersistedState().agentServerConfigs)
  })

  it.each([0, 1, 2])('scrubs migration version %s while preserving endpoint hints', (version) => {
    const migrated = migratePersistedState(
      { agentServerConfigs: canaryConfigs() },
      version,
    ) as Record<string, any>

    expectNoCanaries(migrated)
    expectEndpointHints(migrated.agentServerConfigs)
  })

  it('scrubs malformed migration input and uses persisted version 3', () => {
    const migrated = migratePersistedState(
      {
        agentServerConfigs: {
          pi: null,
          pathology: { llmBaseUrl: 42, apiKey: 'agent-secret-pathology' },
          unknown: { llmBaseUrl: 'https://unknown.example.test', apiKey: 'agent-secret-unknown' },
        },
      },
      1,
    ) as Record<string, any>

    expect(PERSIST_VERSION).toBe(3)
    expect(migrated.agentServerConfigs).toEqual({})
    expectNoCanaries(migrated)
  })

  it('scrubs hydration and merge while preserving every endpoint hint', async () => {
    writeEnvelope(1, {
      _persistedAt: Date.now(),
      agentServerConfigs: canaryConfigs(),
      apiConfig: { llmBaseUrl: 'https://global.example.test/v1', apiKey: 'global-installation-secret' },
      deepResearchApiKey: 'deep-research-secret',
      googleApiKey: 'google-secret',
    })

    await useAppStore.persist.rehydrate()

    expectEndpointHints(useAppStore.getState().agentServerConfigs as any)
    expectNoCanaries(useAppStore.getState())
    expectEndpointHints(readPersistedState().agentServerConfigs)
    expectNoCanaries(readPersistedState())
  })

  it('never hydrates legacy api/proxy credentials and retains the runtime slice', async () => {
    useAppStore.setState({
      apiConfig: {
        apiKey: 'runtime-only-secret',
        llmBaseUrl: 'https://runtime.example.test/v1',
        proxyUrl: 'http://runtime-proxy.example:8080',
      },
    })
    writeEnvelope(2, {
      _persistedAt: Date.now(),
      apiConfig: {
        llmBaseUrl: 'https://persisted.example.test/v1',
        apiKey: 'disk-installation-secret',
        proxyUrl: 'http://disk-user:disk-password@proxy.example:8080',
        persistedNote: 'keep-me',
      },
    })

    await useAppStore.persist.rehydrate()

    const state = useAppStore.getState()
    // The runtime slice keeps credentials held in memory; disk copies are not
    // loaded into it or into the next versioned write.
    expect(state.apiConfig.apiKey).toBe('runtime-only-secret')
    expect(state.apiConfig.proxyUrl).toBe('http://runtime-proxy.example:8080')
    expect(state.apiConfig.llmBaseUrl).toBe('https://persisted.example.test/v1')
    expect((state.apiConfig as any).persistedNote).toBe('keep-me')
    expectNoCanaries(state)
    expect(JSON.stringify(state)).not.toContain('disk-installation-secret')
    expect(JSON.stringify(state)).not.toContain('disk-password')

    const rawEnvelope = JSON.parse(localStorage.getItem(PERSIST_STORAGE_KEY)!)
    expect(rawEnvelope.version).toBe(PERSIST_VERSION)
    const persisted = readPersistedState()
    expect(persisted.apiConfig).toEqual({
      llmBaseUrl: 'https://persisted.example.test/v1',
      persistedNote: 'keep-me',
    })
    expect(JSON.stringify(persisted)).not.toContain('disk-installation-secret')
    expect(JSON.stringify(persisted)).not.toContain('disk-password')
  })

  it('clears all secrets on explicit logout', async () => {
    await expectSignedOutSecretsCleared(() => useAppStore.getState().logout())
  })

  it('clears all secrets on no-token startup', async () => {
    await expectSignedOutSecretsCleared(() => {
      clearToken()
      return useAppStore.getState().loadAuthFromStorage()
    })
  })

  it('clears all secrets when /api/auth/me rejects', async () => {
    setToken('expired-token')
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue({ ok: false }))
    await expectSignedOutSecretsCleared(() => useAppStore.getState().loadAuthFromStorage())
  })

  it('clears all secrets when /api/auth/me throws', async () => {
    setToken('network-token')
    vi.stubGlobal('fetch', vi.fn().mockRejectedValue(new Error('network down')))
    await expectSignedOutSecretsCleared(() => useAppStore.getState().loadAuthFromStorage())
  })
})
