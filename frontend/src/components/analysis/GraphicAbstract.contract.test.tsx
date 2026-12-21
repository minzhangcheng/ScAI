import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { fireEvent, render, screen } from '@testing-library/react'

import { fetchAndDownload } from '../../utils/download'
import { GraphicAbstract } from './GraphicAbstract'

vi.mock('../../utils/download', async () => {
  const actual = await vi.importActual<typeof import('../../utils/download')>(
    '../../utils/download',
  )
  return { ...actual, fetchAndDownload: vi.fn() }
})
vi.mock('../../utils/authStorage', () => ({
  getToken: vi.fn(() => 'test-token'),
  clearToken: vi.fn(),
}))

describe('GraphicAbstract contract', () => {
  let fetchMock: ReturnType<typeof vi.fn>

  beforeEach(() => {
    vi.mocked(fetchAndDownload).mockReset().mockResolvedValue(undefined)
    fetchMock = vi.fn().mockResolvedValue({
      ok: true,
      status: 200,
      blob: async () => new Blob(['image'], { type: 'image/jpeg' }),
    })
    vi.stubGlobal('fetch', fetchMock)
    const NativeURL = URL
    vi.stubGlobal('URL', class extends NativeURL {
      static createObjectURL = vi.fn(() => 'blob:graphic-abstract')
      static revokeObjectURL = vi.fn()
    })
  })

  afterEach(() => {
    vi.unstubAllGlobals()
  })

  it('fetches the report artifact with auth when persisted base64 was stripped', async () => {
    render(
      <GraphicAbstract
        sessionId="session-ga"
        graphicAbstract={{
          id: 'ga-1', prompt: 'Summary', imageBase64: '[image]',
          createdAt: '2026-08-28T00:00:00Z',
        }}
      />,
    )

    expect(await screen.findByAltText('Graphic Abstract')).toHaveAttribute(
      'src', 'blob:graphic-abstract',
    )
    expect(fetchMock).toHaveBeenCalledWith(
      '/api/session/session-ga/report/figure/graphic_abstract.jpg',
      expect.objectContaining({
        headers: expect.objectContaining({ Authorization: 'Bearer test-token' }),
      }),
    )
    fireEvent.click(screen.getByRole('button', { name: 'Download HD' }))
    expect(fetchAndDownload).toHaveBeenCalledWith(
      '/api/session/session-ga/report/figure/graphic_abstract.jpg',
      'graphic_abstract.jpg',
    )
  })

  it('scopes the fallback asset and download to a restored branch', async () => {
    render(
      <GraphicAbstract
        sessionId="session-ga"
        branchId="restore/a b"
        graphicAbstract={{
          id: 'ga-1', prompt: 'Summary', imageBase64: '[image]',
          createdAt: '2026-08-28T00:00:00Z',
        }}
      />,
    )

    expect(await screen.findByAltText('Graphic Abstract')).toHaveAttribute(
      'src', 'blob:graphic-abstract',
    )
    expect(fetchMock).toHaveBeenCalledWith(
      '/api/session/session-ga/report/figure/graphic_abstract.jpg?branch_id=restore%2Fa%20b',
      expect.anything(),
    )
    fireEvent.click(screen.getByRole('button', { name: 'Download HD' }))
    expect(fetchAndDownload).toHaveBeenCalledWith(
      '/api/session/session-ga/report/figure/graphic_abstract.jpg?branch_id=restore%2Fa%20b',
      'graphic_abstract.jpg',
    )
  })

  it('shows a placeholder and hides Download HD when the image fails to load', () => {
    render(
      <GraphicAbstract
        graphicAbstract={{
          id: 'ga-broken',
          prompt: 'Summary',
          imageBase64: 'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==',
          createdAt: '2026-08-28T00:00:00Z',
        }}
      />,
    )

    fireEvent.error(screen.getByAltText('Graphic Abstract'))

    expect(screen.getByText('Graphic abstract image unavailable')).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Download HD' })).not.toBeInTheDocument()
  })
})
