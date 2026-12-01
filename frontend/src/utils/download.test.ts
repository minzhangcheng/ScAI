import { afterEach, describe, expect, it, vi } from 'vitest'
import { authorizedNativeDownload, fetchAndDownload } from './download'

vi.mock('../hooks/useApi', () => ({
  authHeadersForUrl: (url: string) => (
    url.startsWith('/api/') ? { Authorization: 'Bearer test-token' } : {}
  ),
}))

afterEach(() => {
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
})

describe('download response filenames', () => {
  it.each([
    { optIn: true, disposition: 'attachment; filename="stage1_review_v2.html"', expected: 'stage1_review_v2.html' },
    { optIn: false, disposition: 'attachment; filename="stage1_review_v2.html"', expected: 'fallback.html' },
    { optIn: true, disposition: null, expected: 'fallback.html' },
  ])('uses $expected with opt-in $optIn', async ({ optIn, disposition, expected }) => {
    const headers = new Headers()
    if (disposition) headers.set('Content-Disposition', disposition)
    const fetchMock = vi.fn().mockResolvedValue({
      ok: true, headers, blob: async () => new Blob(['report']),
    })
    vi.stubGlobal('fetch', fetchMock)
    vi.stubGlobal('URL', { createObjectURL: vi.fn(() => 'blob:report'), revokeObjectURL: vi.fn() })
    let downloadedFilename = ''
    vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(function (this: HTMLAnchorElement) {
      downloadedFilename = this.download
    })

    await fetchAndDownload('/api/session/s/stage-review-report/v2/html', 'fallback.html',
      optIn ? { preferResponseFilename: true } : undefined)

    expect(downloadedFilename).toBe(expected)
    expect(fetchMock).toHaveBeenCalledWith('/api/session/s/stage-review-report/v2/html', {
      headers: { Authorization: 'Bearer test-token' },
    })
  })

  it('never attaches credentials to an external URL', async () => {
    const fetchMock = vi.fn().mockResolvedValue({
      ok: true, headers: new Headers(), blob: async () => new Blob(['data']),
    })
    vi.stubGlobal('fetch', fetchMock)
    vi.stubGlobal('URL', { createObjectURL: vi.fn(() => 'blob:report'), revokeObjectURL: vi.fn() })
    vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(() => {})

    await fetchAndDownload('https://example.invalid/report.html', 'report.html')

    expect(fetchMock).toHaveBeenCalledWith('https://example.invalid/report.html', {
      headers: {},
    })
  })

  it('uses an authenticated one-shot ticket for native streaming downloads', async () => {
    const ticketUrl = (
      '/api/session/s/file-delivery/ticket?path=%2Fdata%2Fsessions%2Fs%2Fmatrix.h5ad'
    )
    const downloadUrl = '/api/session/s/file-delivery/download?token=one-shot'
    const fetchMock = vi.fn().mockResolvedValue({
      ok: true,
      json: async () => ({ download_url: downloadUrl, filename: 'matrix.h5ad' }),
    })
    vi.stubGlobal('fetch', fetchMock)
    const clicked: HTMLAnchorElement[] = []
    vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(function (
      this: HTMLAnchorElement,
    ) {
      clicked.push(this)
    })

    await authorizedNativeDownload(ticketUrl, 'fallback.h5ad')

    expect(fetchMock).toHaveBeenCalledWith(ticketUrl, {
      headers: { Authorization: 'Bearer test-token' },
      credentials: 'same-origin',
    })
    expect(clicked).toHaveLength(1)
    expect(clicked[0]?.href).toContain('/api/session/s/file-delivery/download?token=one-shot')
    expect(clicked[0]?.download).toBe('matrix.h5ad')
  })

  it('rejects an untrusted ticket download URL', async () => {
    const fetchMock = vi.fn().mockResolvedValue({
      ok: true,
      json: async () => ({
        download_url: 'https://example.invalid/steal',
        filename: 'data.bin',
      }),
    })
    vi.stubGlobal('fetch', fetchMock)

    await expect(authorizedNativeDownload(
      '/api/session/s/file-delivery/ticket?path=%2Ftmp%2Fdata.bin',
      'data.bin',
    )).rejects.toThrow('permitted URL')
  })
})
