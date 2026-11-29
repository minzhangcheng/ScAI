import { afterEach, it, expect, vi } from 'vitest'
import { migratePersistedState, partialize } from '../appStore'

afterEach(() => {
  vi.restoreAllMocks()
})

it('does not persist api keys or proxy credentials (nested or top-level)', () => {
  const state = {
    apiConfig: {
      apiKey: 'sk-1',
      llmBaseUrl: 'http://x',
      proxyUrl: 'http://proxy-user:proxy-pass@proxy.example:8080',
      persistedNote: 'keep-me',
    },
    deepResearchApiKey: 'sk-2',
    googleApiKey: 'sk-3',
    language: 'en',
    prompts: {},
    models: {},
    temperatures: {},
    maxRounds: 5,
    roundWaitSeconds: 300,
    agentServerConfigs: {},
    agentVisionSettings: {},
    literatureMode: 'disabled',
    deepResearchModel: '',
    deepResearchLlmBaseUrl: '',
    pubmedEmail: '',
    literatureMaxSearchRounds: 3,
    messagePanelWidth: 400,
    chatMessages: [],
    messages: [{ id: '1', type: 'findings', content: { suggestions: 'x' } }],
  } as any
  const persisted = partialize(state)
  expect(persisted.apiConfig).toEqual({
    llmBaseUrl: 'http://x',
    persistedNote: 'keep-me',
  })
  expect((persisted.apiConfig as any).apiKey).toBeUndefined()
  expect((persisted.apiConfig as any).proxyUrl).toBeUndefined()
  expect(JSON.stringify(persisted)).not.toContain('proxy-pass')
  expect((persisted as any).deepResearchApiKey).toBeUndefined()
  expect((persisted as any).googleApiKey).toBeUndefined()
})

it('migration removes legacy API and proxy credentials but keeps the config shape', () => {
  const migrated = migratePersistedState({
    apiConfig: {
      apiKey: 'disk-api-key',
      llmBaseUrl: 'https://gateway.example/v1',
      proxyUrl: 'http://proxy-user:proxy-pass@proxy.example:8080',
      persistedNote: 'keep-me',
    },
    deepResearchApiKey: 'disk-research-key',
    googleApiKey: 'disk-google-key',
  }, 2) as Record<string, any>

  expect(migrated.apiConfig).toEqual({
    llmBaseUrl: 'https://gateway.example/v1',
    persistedNote: 'keep-me',
  })
  expect(migrated.deepResearchApiKey).toBeUndefined()
  expect(migrated.googleApiKey).toBeUndefined()
  expect(JSON.stringify(migrated)).not.toContain('disk-api-key')
  expect(JSON.stringify(migrated)).not.toContain('proxy-pass')

  const malformed = migratePersistedState({ apiConfig: 'legacy-secret' }, 2)
  expect((malformed as Record<string, unknown>).apiConfig).toBeUndefined()
})

it('does not persist realtime messages (server-authoritative, re-hydrated from /load)', () => {
  const state = {
    apiConfig: { apiKey: '', llmBaseUrl: '', proxyUrl: '' },
    chatMessages: [{ id: 'c1', figures: [] }],
    messages: [{ id: '1', type: 'findings', content: {} }],
    currentSession: { id: 's1' },
  } as any
  const persisted = partialize(state) as any
  // Realtime messages must NOT be persisted; they come back from the server.
  expect(persisted.messages).toBeUndefined()
  // Chat messages and session are still persisted (different restore sources).
  expect(persisted.chatMessages).toHaveLength(1)
  expect(persisted.currentSession).toEqual({ id: 's1' })
})

it('omits authoritative and image-heavy transient state from the local cache', () => {
  const state = {
    apiConfig: { apiKey: '', llmBaseUrl: '', proxyUrl: '' },
    chatMessages: [{ id: 'c1', figures: [{ name: 'plot', base64: 'encoded-image' }] }],
    messages: [{ id: '1', type: 'figure', content: { image: 'encoded-image' } }],
    currentSession: {
      id: 's1',
      curationReviewContext: { image_base64: 'encoded-review-image' },
    },
  } as any

  const persisted = partialize(state) as any
  expect(persisted.messages).toBeUndefined()
  expect(persisted.currentSession.curationReviewContext).toBeUndefined()
  expect(persisted.chatMessages[0].figures[0].base64).toBeUndefined()
})

it('swallows quota failures from the persistence adapter', async () => {
  const { quotaSafeLocalStorage } = await import('../persistence')
  const warn = vi.spyOn(console, 'warn').mockImplementation(() => {})
  const storage = quotaSafeLocalStorage as Storage
  const setItem = vi.spyOn(Storage.prototype, 'setItem').mockImplementation(() => {
    throw new DOMException('quota', 'QuotaExceededError')
  })

  expect(() => storage.setItem('scai-test', 'value')).not.toThrow()
  setItem.mockRestore()
  warn.mockRestore()
})
