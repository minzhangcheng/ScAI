/**
 * URL classification shared by API calls, downloads, image previews and
 * report links.  Authentication is only ever attached to same-origin /api
 * paths; imported or model-authored URLs never receive the bearer token.
 */

const API_PATH_PREFIX = '/api'

function currentOrigin(): string {
  if (typeof window !== 'undefined' && window.location?.origin) {
    return window.location.origin
  }
  return 'http://localhost'
}

export function parseTrustedApiUrl(value: string | null | undefined): URL | null {
  const trimmed = typeof value === 'string' ? value.trim() : ''
  if (!trimmed) return null
  try {
    const parsed = new URL(trimmed, currentOrigin())
    if (parsed.origin !== currentOrigin()) return null
    if (parsed.username || parsed.password) return null
    if (parsed.pathname !== API_PATH_PREFIX && !parsed.pathname.startsWith(`${API_PATH_PREFIX}/`)) {
      return null
    }
    return parsed
  } catch {
    return null
  }
}

export function isTrustedApiUrl(value: string | null | undefined): boolean {
  return parseTrustedApiUrl(value) !== null
}

/** Normalise a server-provided report URL to a same-origin /api URL, or drop it. */
export function normalizeTrustedApiUrl(value: string | null | undefined): string | undefined {
  const parsed = parseTrustedApiUrl(value)
  if (!parsed) return undefined
  return `${parsed.pathname}${parsed.search}${parsed.hash}`
}

/**
 * Return an href safe to place in markdown output.  Same-origin /api paths are
 * not navigation targets here: opening one in a new tab carries no
 * Authorization header.  Report-aware consumers call safeReportMarkdownHref,
 * which maps legitimate report API links to the protected preview route.
 */
export function safeMarkdownHref(value: string | null | undefined): string | undefined {
  const trimmed = typeof value === 'string' ? value.trim() : ''
  if (!trimmed) return undefined
  if (trimmed.startsWith('#')) return trimmed
  try {
    const parsed = new URL(trimmed, currentOrigin())
    if (parsed.protocol === 'http:' || parsed.protocol === 'https:') {
      if (parsed.origin === currentOrigin() && parsed.pathname.startsWith(`${API_PATH_PREFIX}/`)) {
        return undefined
      }
      return parsed.href
    }
    if (parsed.protocol === 'mailto:') return parsed.href
    return undefined
  } catch {
    return undefined
  }
}

/** Only inline raster data URIs are accepted as markdown image sources. */
export function safeMarkdownImageSrc(value: string | null | undefined): string | undefined {
  const trimmed = typeof value === 'string' ? value.trim() : ''
  return /^data:image\/(?:png|jpe?g|gif|webp|bmp|avif);base64,[a-z0-9+/=\s]+$/i.test(trimmed)
    ? trimmed
    : undefined
}
