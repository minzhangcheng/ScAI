import { render, screen, waitFor } from '@testing-library/react'
import { MemoryRouter } from 'react-router-dom'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { ReportPreview } from './ReportPreview'

vi.mock('../hooks/useApi', () => ({
  authHeadersForUrl: () => ({}),
}))
vi.mock('../utils/download', () => ({ fetchAndDownload: vi.fn() }))
vi.mock('../components/report/StructuredReport', () => ({
  StructuredReport: () => null,
}))

function htmlResponse(headerBranch: string): Response {
  return new Response('<html><body><p>Readable report</p></body></html>', {
    status: 200,
    headers: {
      'Content-Type': 'text/html',
      'X-Report-Branch-Id': headerBranch,
    },
  })
}

function renderTarget(search: string) {
  return render(
    <MemoryRouter initialEntries={[`/report-preview?${search}`]}>
      <ReportPreview />
    </MemoryRouter>,
  )
}

afterEach(() => {
  vi.unstubAllGlobals()
})

describe('Report preview HTML and optional inventory', () => {
  it('publishes the readable document while the inventory request hangs', async () => {
    const fetchMock = vi.fn((input: RequestInfo | URL) => {
      const url = String(input)
      return url.includes('resources_only=1')
        ? new Promise<Response>(() => undefined)
        : Promise.resolve(htmlResponse('restore-%CE%B2'))
    })
    vi.stubGlobal('fetch', fetchMock)

    renderTarget('session_id=s&kind=exploration')
    const frame = await screen.findByTitle('Report preview')

    expect(frame.getAttribute('srcdoc')).toContain('Readable report')
    expect(screen.queryByText('Loading report...')).not.toBeInTheDocument()
    expect(fetchMock.mock.calls.map(call => String(call[0]))).toContain(
      '/api/session/s/report/preview?resources_only=1&branch_id=restore-%CE%B2',
    )
  })

  it('keeps the readable document when the inventory fails', async () => {
    const fetchMock = vi.fn((input: RequestInfo | URL) => {
      const url = String(input)
      return Promise.resolve(url.includes('resources_only=1')
        ? new Response('inventory unavailable', { status: 500 })
        : htmlResponse('restore-a'))
    })
    vi.stubGlobal('fetch', fetchMock)

    renderTarget('session_id=s&kind=exploration')
    const frame = await screen.findByTitle('Report preview')

    expect(frame.getAttribute('srcdoc')).toContain('Readable report')
    expect(screen.queryByRole('alert')).not.toBeInTheDocument()
    await waitFor(() => expect(fetchMock).toHaveBeenCalledTimes(2))
  })

  it('keeps the text and omits assets when the explicit branch disagrees', async () => {
    const fetchMock = vi.fn(() => Promise.resolve(htmlResponse('restore-a')))
    vi.stubGlobal('fetch', fetchMock)

    renderTarget('session_id=s&kind=exploration&branch_id=main')
    const frame = await screen.findByTitle('Report preview')

    expect(frame.getAttribute('srcdoc')).toContain('Readable report')
    expect(fetchMock).toHaveBeenCalledTimes(1)
  })
})
