import { useEffect, useMemo, useState } from 'react'

import { authHeadersForUrl } from '../../hooks/useApi'
import { fetchAndDownload } from '../../utils/download'
import { prepareStaticReportHtml } from '../../utils/reportPreview'
import { safeMarkdownImageSrc } from '../../utils/urlSafety'

type Props = {
  html: string
  title: string
  sessionId?: string
  branchId?: string | null
  resources: string[]
}

/** Decode one API path segment, keeping the raw name when it is malformed. */
function decodedFilename(url: string): string {
  const raw = url.split(/[?#]/, 1)[0].split('/').pop() || ''
  try {
    return decodeURIComponent(raw)
  } catch {
    return raw
  }
}

async function inlineRaster(url: string, signal: AbortSignal): Promise<string | undefined> {
  const response = await fetch(url, { headers: authHeadersForUrl(url), credentials: 'same-origin', signal })
  if (!response.ok) return
  const blob = await response.blob()
  if (!/^image\/(?:png|jpe?g|gif|webp|bmp|avif)$/i.test(blob.type)) return
  const data = await new Promise<string>((resolve, reject) => {
    const reader = new FileReader()
    reader.onload = () => resolve(String(reader.result))
    reader.onerror = () => reject(reader.error)
    reader.readAsDataURL(blob)
  })
  return safeMarkdownImageSrc(data)
}

export function LegacyReportFrame({ html, title, sessionId, branchId, resources }: Props) {
  const resourceKey = JSON.stringify(resources)
  const content = useMemo(() => prepareStaticReportHtml(html, {
    sessionId, branchId, allowedResources: JSON.parse(resourceKey) as string[],
  }), [html, sessionId, branchId, resourceKey])
  const [rendered, setRendered] = useState<{ source: string; html: string } | null>(null)
  const [error, setError] = useState('')
  const downloads = useMemo(() => {
    const doc = new DOMParser().parseFromString(content, 'text/html')
    return Array.from(doc.querySelectorAll<HTMLElement>('[data-report-download]')).map(el => ({
      url: el.dataset.reportDownload!,
      label: el.textContent?.trim() || decodedFilename(el.dataset.reportDownload!),
    }))
  }, [content])

  useEffect(() => {
    const controller = new AbortController()
    setError('')
    const doc = new DOMParser().parseFromString(content, 'text/html')
    const images = Array.from(doc.querySelectorAll<HTMLImageElement>('img[data-report-image]'))
    void (async () => {
      for (const img of images) {
        if (controller.signal.aborted) return
        try {
          const data = await inlineRaster(img.dataset.reportImage!, controller.signal)
          if (data) img.setAttribute('src', data)
        } catch {
          // Preserve the remaining readable report if one resource is unavailable.
        }
      }
      if (!controller.signal.aborted && images.length) {
        setRendered({ source: content, html: '<!DOCTYPE html>' + doc.documentElement.outerHTML })
      }
    })()
    return () => controller.abort()
  }, [content])

  return <>
    <iframe title={title} sandbox="" referrerPolicy="no-referrer"
      className="publication-canvas min-h-0 w-full flex-1 border-0"
      srcDoc={rendered?.source === content ? rendered.html : content} />
    {downloads.length > 0 && <div className="flex flex-wrap gap-3 p-2">
      {downloads.map(({ url, label }, index) => <button key={index} type="button" className="underline"
        onClick={() => void fetchAndDownload(url, decodedFilename(url), {
          preferResponseFilename: true,
        }).catch(() => setError('Download failed.'))}>{label}</button>)}
    </div>}
    {error && <p role="alert">{error}</p>}
  </>
}
