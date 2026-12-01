import { describe, expect, it } from 'vitest'

import {
  isTrustedApiUrl, normalizeTrustedApiUrl, safeMarkdownHref, safeMarkdownImageSrc,
} from './urlSafety'
import {
  decodeReportBranchHeader, prepareStaticReportHtml, reportPreviewRoute,
  reportPreviewRouteFromUrl, reportResourcePaths, reportResourcesUrlForTarget,
  safeReportMarkdownHref, servedReportBranch, targetFromSearchParams,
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

  // Both dynamic kinds decode their own path segment exactly once, including
  // an encoded slash and a second escape.
  it.each([
    ['/api/session/s/stage-review-report/r%2F1/html',
      '/report-preview?session_id=s&kind=stage-review&report_id=r%2F1'],
    ['/api/session/s/round-report/seg%2F1/html',
      '/report-preview?session_id=s&kind=round&segment_id=seg%2F1'],
    ['/api/session/s/round-report/a%2525b/html',
      '/report-preview?session_id=s&kind=round&segment_id=a%2525b'],
  ])('decodes %s exactly once', (path, expected) => {
    expect(reportPreviewRouteFromUrl(path)).toBe(expected)
    expect(safeReportMarkdownHref(path)).toBe(expected)
  })

  it('treats a malformed dynamic escape as a non-target, not a thrown URL error', () => {
    expect(reportPreviewRouteFromUrl('/api/session/s/stage-review-report/r%ZZ/html')).toBeNull()
    expect(reportPreviewRouteFromUrl('/api/session/s/round-report/seg%ZZ/html')).toBeNull()
    expect(safeReportMarkdownHref('/api/session/s/round-report/seg%ZZ/html')).toBeUndefined()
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
    const doc = new DOMParser().parseFromString(html, 'text/html')
    expect(doc.head.querySelectorAll('title')).toHaveLength(1)
    expect(doc.title).toBe('R')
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
      + '<img src="figures/owned.png"><img src="figures/Panel%20A.png">'
      + '<img src="figures/unlisted.png">'
      + '<img src="data:image/png;base64,AAAA">'
      + '</body>',
      { sessionId: 's', allowedResources: ['figures/owned.png', 'figures/Panel A.png'] },
    )
    expect(html).toContain('/api/session/s/report/figures/owned.png')
    expect(html).toContain('/api/session/s/report/figures/Panel%20A.png')
    expect(html).not.toContain('unlisted.png')
    expect(html).toContain('data:image/png;base64,AAAA')

    const pdf = prepareStaticReportHtml(
      '<body><a href="figures/plot.pdf">PDF</a></body>',
      { sessionId: 's', branchId: 'restore-a', allowedResources: ['figures/plot.pdf'] },
    )
    expect(pdf).toContain(
      'data-report-download="/api/session/s/report/figures/plot.pdf?branch_id=restore-a"',
    )
  })

  it('injects one fixed application style and never report-authored CSS', () => {
    const html = prepareStaticReportHtml(
      '<html><head><style>body{background:url(https://evil.invalid/x)}</style></head>'
      + '<body><p>ok</p></body></html>',
    )
    const doc = new DOMParser().parseFromString(html, 'text/html')
    const styles = doc.querySelectorAll('head style')
    const styleText = styles[0]?.textContent || ''
    expect(styles).toHaveLength(1)
    expect(styleText).toContain('a[href] {')
    expect(styleText).toContain('a[href]:hover {')
    expect(styleText).toContain('table')
    expect(styleText).toContain('figure')
    expect(styleText).toContain('.badge-high')
    expect(styleText).toContain('.badge-medium')
    expect(styleText).toContain('.badge-low')
    expect(styleText).not.toContain('.status-approved')
    expect(styleText).not.toContain('evil.invalid')
    expect(html).not.toContain('<link')
  })

  it('binds only matching inventory files and keeps JPG/PDF-only figure paths', () => {
    expect(reportResourcePaths({
      session_id: 's', branch_id: 'restore-a',
      figures: ['plot.png', 'scan.jpg', 'plot.pdf', 'only.pdf', 'nested/plot.png'],
      tables: ['results.csv'],
    }, 's', 'restore-a')).toEqual([
      'figures/plot.png', 'figures/scan.jpg', 'figures/plot.pdf',
      'figures/only.pdf', 'tables/results.csv',
    ])
    expect(reportResourcePaths({
      session_id: 's', branch_id: 'main', figures: ['plot.png'],
    }, 's', 'restore-a')).toEqual([])
    // A missing branch on either side is never treated as main.
    expect(reportResourcePaths({
      session_id: 's', figures: ['plot.png'],
    }, 's', 'main')).toEqual([])
    expect(reportResourcePaths({
      session_id: 's', branch_id: 'main', figures: ['plot.png'],
    }, 's', undefined)).toEqual([])
    expect(reportResourcesUrlForTarget({
      sessionId: 's', kind: 'exploration', branchId: 'restore/a',
    })).toBe('/api/session/s/report/preview?resources_only=1&branch_id=restore%2Fa')
  })

  it('decodes the single lineage header exactly once and drops disagreement', () => {
    expect(decodeReportBranchHeader('restore-%CE%B2%20100%25')).toBe('restore-β 100%')
    expect(decodeReportBranchHeader('a%2525b')).toBe('a%25b')
    expect(decodeReportBranchHeader('100%')).toBeUndefined()
    expect(servedReportBranch(undefined, 'restore-%CE%B2%20100%25')).toBe('restore-β 100%')
    expect(reportResourcesUrlForTarget(
      { sessionId: 's', kind: 'exploration' }, 'restore-β 100%',
    )).toBe('/api/session/s/report/preview?resources_only=1&branch_id=restore-%CE%B2+100%25')
    expect(servedReportBranch('restore-a', 'restore-a')).toBe('restore-a')
    // An explicit branch that disagrees with the served document keeps the
    // readable text but binds no assets.
    expect(servedReportBranch('main', 'restore-a')).toBeUndefined()
    expect(servedReportBranch(undefined, undefined)).toBeUndefined()
    expect(servedReportBranch('restore-a', undefined)).toBe('restore-a')
  })
})
