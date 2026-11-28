import { authHeadersForUrl } from '../hooks/useApi'
import { isTrustedApiUrl } from './urlSafety'

/** Error thrown by fetchAndDownload on a non-OK response, carrying the HTTP status. */
export class FetchError extends Error {
  constructor(public readonly status: number, message: string) {
    super(message)
    this.name = 'FetchError'
  }
}

/**
 * Download a Blob as a file by creating a temporary anchor element.
 * Handles Object URL lifecycle (create + revoke).
 */
export function downloadBlob(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob)
  const a = document.createElement('a')
  a.href = url
  a.download = filename
  document.body.appendChild(a)
  a.click()
  document.body.removeChild(a)
  URL.revokeObjectURL(url)
}

/**
 * Fetch a URL with auth, convert the response to a Blob, and trigger a download.
 * Uses the supplied filename unless response filenames are explicitly requested.
 * Throws on non-OK responses.
 */
export async function fetchAndDownload(
  url: string,
  filename: string,
  options?: RequestInit & { preferResponseFilename?: boolean }
): Promise<void> {
  const { preferResponseFilename = false, ...requestOptions } = options ?? {}
  // Only same-origin /api URLs receive the bearer token.  External or
  // imported URLs are still downloadable, but never with credentials.
  const mergedHeaders = {
    ...authHeadersForUrl(String(url)),
    ...(requestOptions.headers as Record<string, string> || {}),
  }
  const response = await fetch(url, { ...requestOptions, headers: mergedHeaders })
  if (!response.ok) {
    const errorText = (await response.text().catch(() => 'Unknown error')).slice(0, 1000)
    throw new FetchError(response.status, `Download failed (${response.status}): ${errorText}`)
  }
  const blob = await response.blob()
  const disposition = preferResponseFilename ? response.headers.get('Content-Disposition') : null
  const match = disposition?.match(/(?:^|;)\s*filename\s*=\s*(?:"([^"]+)"|([^;]+))/i)
  const responseFilename = (match?.[1] ?? match?.[2])?.trim()
  downloadBlob(blob, responseFilename || filename)
}

interface FileDeliveryTicket {
  download_url?: unknown
  filename?: unknown
}

/**
 * Ask the authenticated API for a short-lived, single-file delivery ticket and
 * hand the resulting same-origin URL to a native <a download> navigation.
 *
 * This keeps large source data streaming through the browser instead of
 * buffering the whole response in a Blob.  Only one exact file is bound to the
 * ticket; it is single-use and expires quickly.  The ticket URL itself is never
 * stored in a report or session record.
 */
export async function authorizedNativeDownload(
  ticketUrl: string,
  fallbackFilename: string,
): Promise<void> {
  if (!isTrustedApiUrl(ticketUrl)) {
    throw new Error('File delivery must use a same-origin API URL')
  }
  const response = await fetch(ticketUrl, {
    headers: authHeadersForUrl(ticketUrl),
    credentials: 'same-origin',
  })
  if (!response.ok) {
    const errorText = (await response.text().catch(() => 'Unknown error')).slice(0, 1000)
    throw new FetchError(
      response.status,
      `File delivery failed (${response.status}): ${errorText}`,
    )
  }
  const ticket = await response.json() as FileDeliveryTicket
  const downloadUrl = typeof ticket.download_url === 'string'
    ? ticket.download_url
    : ''
  if (!isTrustedApiUrl(downloadUrl)) {
    throw new Error('File delivery ticket did not return a permitted URL')
  }
  const filename = typeof ticket.filename === 'string' && ticket.filename
    ? ticket.filename
    : fallbackFilename
  const link = document.createElement('a')
  link.href = downloadUrl
  link.download = filename
  document.body.appendChild(link)
  link.click()
  document.body.removeChild(link)
}
