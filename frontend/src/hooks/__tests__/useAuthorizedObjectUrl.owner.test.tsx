import { act, renderHook } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { useAuthorizedObjectUrl } from '../useAuthorizedObjectUrl'

vi.mock('../../utils/authStorage', () => ({
  getToken: vi.fn(() => 'test-token'),
  clearToken: vi.fn(),
}))

describe('authorized object URL ownership', () => {
  let resolvers: Array<(response: Response) => void>
  let signals: AbortSignal[]
  let fetchMock: ReturnType<typeof vi.fn>
  const revokeObjectURL = vi.fn()

  const imageResponse = () => ({
    ok: true,
    status: 200,
    blob: async () => new Blob(['image'], { type: 'image/png' }),
  } as Response)

  beforeEach(() => {
    resolvers = []
    signals = []
    fetchMock = vi.fn((url: string, options?: RequestInit) => {
      expect(url).toBe('/api/session/s/figure/f/png')
      signals.push(options?.signal as AbortSignal)
      return new Promise<Response>((resolve) => {
        resolvers.push(resolve)
      })
    })
    vi.stubGlobal('fetch', fetchMock)
    const NativeURL = URL
    vi.stubGlobal('URL', class extends NativeURL {
      static createObjectURL = vi.fn(() => 'blob:authorized')
      static revokeObjectURL = revokeObjectURL
    })
  })

  afterEach(() => {
    vi.unstubAllGlobals()
  })

  it('aborts and discards a late image response after the owner changes', async () => {
    const { result, rerender } = renderHook(
      ({ owner }: { owner: string }) => useAuthorizedObjectUrl(
        '/api/session/s/figure/f/png',
        owner,
      ),
      { initialProps: { owner: 'session-a|main' } },
    )

    expect(result.current).toBeNull()
    rerender({ owner: 'session-b|main' })

    expect(signals).toHaveLength(2)
    expect(signals[0].aborted).toBe(true)

    await act(async () => {
      resolvers[0](imageResponse())
      await Promise.resolve()
      await Promise.resolve()
    })
    expect(result.current).toBeNull()
    expect(revokeObjectURL).not.toHaveBeenCalled()

    await act(async () => {
      resolvers[1](imageResponse())
      await Promise.resolve()
      await Promise.resolve()
    })
    expect(result.current).toBe('blob:authorized')
  })

  it('does not request an untrusted or external image URL', () => {
    renderHook(() => useAuthorizedObjectUrl(
      'https://example.invalid/private.png',
      'session-a|main',
    ))
    expect(fetchMock).not.toHaveBeenCalled()
  })

  it('discards a response whose MIME type is not a raster image', async () => {
    fetchMock.mockResolvedValueOnce({
      ok: true,
      status: 200,
      headers: new Headers({ 'content-type': 'text/html' }),
      blob: async () => new Blob(['<html>not an image</html>'], { type: 'text/html' }),
    } as Response)
    const { result } = renderHook(() => useAuthorizedObjectUrl(
      '/api/session/s/figure/f/png',
      'session-a|main',
    ))

    await act(async () => {
      await Promise.resolve()
      await Promise.resolve()
    })
    expect(result.current).toBeNull()
  })
})
