import { useEffect, useState } from 'react'

import { authHeadersForUrl } from './useApi'
import { isTrustedApiUrl } from '../utils/urlSafety'

interface OwnedObjectUrl {
  ownerKey: string
  sourceUrl: string
  objectUrl: string
}

const RASTER_IMAGE_MIME = /^image\/(?:png|jpe?g|gif|webp|bmp|avif|tiff)$/i

function rasterMimeType(response: Response, blob: Blob): string {
  const header = response.headers?.get?.('content-type') ?? ''
  const fromHeader = header.split(';', 1)[0].trim()
  if (fromHeader) return fromHeader
  return blob.type.split(';', 1)[0].trim()
}

/**
 * Fetch one permitted same-origin /api image with authentication and expose it
 * as a lifecycle-scoped object URL.  An owner change, URL change or unmount
 * aborts the request and revokes the previous URL; a response that arrives
 * after its owner was retired is discarded.
 */
export function useAuthorizedObjectUrl(
  sourceUrl: string | null | undefined,
  ownerKey: string | null | undefined,
): string | null {
  const normalizedSource = typeof sourceUrl === 'string' ? sourceUrl.trim() : ''
  const normalizedOwner = ownerKey ?? ''
  const [owned, setOwned] = useState<OwnedObjectUrl | null>(null)

  useEffect(() => {
    if (!normalizedSource || !isTrustedApiUrl(normalizedSource)) {
      setOwned(null)
      return
    }
    let active = true
    let createdUrl: string | null = null
    const controller = new AbortController()

    setOwned(null)
    fetch(normalizedSource, {
      headers: authHeadersForUrl(normalizedSource),
      signal: controller.signal,
      credentials: 'same-origin',
    })
      .then(async (response) => {
        if (!response.ok) throw new Error(`Image request failed (${response.status})`)
        const blob = await response.blob()
        if (!RASTER_IMAGE_MIME.test(rasterMimeType(response, blob))) {
          throw new Error('Image request returned a non-raster response')
        }
        return blob
      })
      .then((blob) => {
        if (!active) return
        createdUrl = URL.createObjectURL(blob)
        setOwned({
          ownerKey: normalizedOwner,
          sourceUrl: normalizedSource,
          objectUrl: createdUrl,
        })
      })
      .catch((error: unknown) => {
        if (!active || (error instanceof DOMException && error.name === 'AbortError')) return
        setOwned(null)
      })

    return () => {
      active = false
      controller.abort()
      if (createdUrl) {
        URL.revokeObjectURL(createdUrl)
        createdUrl = null
      }
    }
  }, [normalizedSource, normalizedOwner])

  if (
    !owned
    || owned.ownerKey !== normalizedOwner
    || owned.sourceUrl !== normalizedSource
  ) {
    return null
  }
  return owned.objectUrl
}
