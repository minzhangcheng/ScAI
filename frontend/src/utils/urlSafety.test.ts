import { describe, expect, it } from 'vitest'

import {
  isTrustedApiUrl, normalizeTrustedApiUrl, safeMarkdownHref, safeMarkdownImageSrc,
} from './urlSafety'
import {
  prepareStaticReportHtml, reportPreviewRoute, reportPreviewRouteFromUrl,
  safeReportMarkdownHref, targetFromSearchParams,
} from './reportPreview'

describe('URL safety', () => {
  it('accepts only same-origin /api paths for authenticated fetches', () => {
    expect(isTrustedApiUrl('/api/session/s/report/figure/f.png')).toBe(true)
    expect(isTrustedApiUrl('https://example.invalid/api/session/s/report/figure/f.png')).toBe(false)
    expect(isTrustedApiUrl('//example.invalid/api/session/s/file')).toBe(false)
    expect(isTrustedApiUrl('javascript:')).toBe(false)
    expect(isTrustedApiUrl('/login')).toBe(false)
  })

  it('normalises absolute same-origin API URLs and rejects imported ones', () => {
    expect(normalizeTrustedApiUrl('/api/session/s/report/html?branch_id=a%20b')).toBe(
      '/api/session/s/report/html?branch_id=a%20b',
    )
    expect(normalizeTrustedApiUrl('https://evil.invalid/api/session/s/report/html')).toBeUndefined()
    expect(normalizeTrustedApiUrl('javascript:')).toBeUndefined()
  })

  it('blocks script and API links in controlled markdown', () => {
    expect(safeMarkdownHref('javascript:')).toBeUndefined()
    expect(safeMarkdownHref('/api/session/s/report/html')).toBeUndefined()
    expect(safeMarkdownHref('#figure-2')).toBe('#figure-2')
    expect(safeMarkdownHref('https://pubmed.ncbi.nlm.nih.gov/1/')).toContain('pubmed')
  })

  it('keeps legitimate report links by routing them through the app', () => {
    expect(safeReportMarkdownHref('/api/session/s/report/html')).toBe(
      '/report-preview?session_id=s&kind=detailed',
    )
    expect(safeReportMarkdownHref(
      '/api/session/s/exploration-report/html?branch_id=restore%2Fa',
    )).toBe(
      '/report-preview?session_id=s&kind=exploration&branch_id=restore%2Fa',
    )
    expect(safeReportMarkdownHref('javascript:')).toBeUndefined()
  })

  it('accepts only raster data image sources', () => {
    expect(safeMarkdownImageSrc('data:image/png;base64,AAAA')).toBe(
      'data:image/png;base64,AAAA',
    )
    expect(safeMarkdownImageSrc('javascript:')).toBeUndefined()
    expect(safeMarkdownImageSrc('https://tracker.invalid/pixel.png')).toBeUndefined()
  })
})

describe('report preview targets', () => {
  it('maps a server report URL to the protected application route', () => {
    expect(reportPreviewRouteFromUrl(
      '/api/session/s/exploration-report/html?branch_id=restore%2Fa',
    )).toBe(
      '/report-preview?session_id=s&kind=exploration&branch_id=restore%2Fa',
    )
    expect(reportPreviewRouteFromUrl('/api/session/s/stage-review-report/r1/html')).toBe(
      '/report-preview?session_id=s&kind=stage-review&report_id=r1',
    )
    expect(reportPreviewRouteFromUrl('https://evil.invalid/api/session/s/report/html')).toBeNull()
    expect(reportPreviewRouteFromUrl('/api/session/s/report/figure/x.png')).toBeNull()
  })

  it('rejects malformed in-app preview parameters', () => {
    expect(targetFromSearchParams(new URLSearchParams(
      'session_id=s&kind=exploration',
    ))).toMatchObject({ sessionId: 's', kind: 'exploration' })
    expect(targetFromSearchParams(new URLSearchParams('session_id=..&kind=detailed'))).toBeNull()
    expect(targetFromSearchParams(new URLSearchParams('session_id=s&kind=unknown'))).toBeNull()
    expect(targetFromSearchParams(new URLSearchParams(
      'session_id=s&kind=stage-review',
    ))).toBeNull()
    expect(reportPreviewRoute({ sessionId: 's', kind: 'detailed', branchId: 'a b' })).toBe(
      '/report-preview?session_id=s&kind=detailed&branch_id=a+b',
    )
  })

  it('strips scripts and injects a static CSP before sandboxed rendering', () => {
    const html = prepareStaticReportHtml(
      '<html><head><title>R</title></head><body><script></script><p>ok</p></body></html>',
    )
    expect(html).not.toContain('<script')
    expect(html).toContain("script-src 'none'")
    expect(html).toContain('<p>ok</p>')
  })

  it('rebuilds legacy HTML from an allowlist instead of deleting scripts only', () => {
    const html = prepareStaticReportHtml(
      '<html><body>'
      + '<p onclick="" style="color:red">ok</p>'
      + '<a href="javascript:">bad</a>'
      + '<a href="https://pubmed.ncbi.nlm.nih.gov/1/">paper</a>'
      + '<iframe src="https://evil.invalid"></iframe>'
      + '<img src="javascript:" onerror="">'
      + '<svg onload=""><circle /></svg>'
      + '</body></html>',
    )
    expect(html).toContain('<p style="color:red">ok</p>')
    expect(html).toContain('https://pubmed.ncbi.nlm.nih.gov/1/')
    expect(html).not.toContain('onclick')
    expect(html).not.toContain('onerror')
    expect(html).not.toContain('javascript:')
    expect(html).not.toContain('<iframe')
    expect(html).not.toContain('<svg')
  })

  it('admits only current-report resources into the static preview', () => {
    const html = prepareStaticReportHtml(
      '<body>'
      + '<img src="figures/owned.png">'
      + '<img src="figures/unlisted.png">'
      + '<img src="data:image/png;base64,AAAA">'
      + '</body>',
      { sessionId: 's', allowedResources: ['figures/owned.png'] },
    )
    expect(html).toContain('/api/session/s/report/figures/owned.png')
    expect(html).not.toContain('unlisted.png')
    expect(html).toContain('data:image/png;base64,AAAA')
  })
})
