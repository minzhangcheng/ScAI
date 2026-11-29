import katex from 'katex'

import { API_BASE } from '../constants/api'
import { reportBranchQuery } from './reportBranch'
import {
  parseTrustedApiUrl,
  safeMarkdownHref,
} from './urlSafety'

export type ReportPreviewKind =
  | 'detailed'
  | 'exploration'
  | 'annotation'
  | 'integration'
  | 'stage-review'
  | 'round'

export interface ReportPreviewTarget {
  sessionId: string
  kind: ReportPreviewKind
  branchId?: string
  reportId?: string
  segmentId?: string
}

const SESSION_ID = /^[A-Za-z0-9_-]{1,128}$/
const KIND_VALUES: ReportPreviewKind[] = [
  'detailed', 'exploration', 'annotation', 'integration', 'stage-review', 'round',
]

/** Decode one already-split path segment exactly once; malformed escapes fail. */
function decodeReportPathSegment(value: string): string | null {
  try {
    return decodeURIComponent(value)
  } catch {
    return null
  }
}

function targetFromApiPath(pathname: string): ReportPreviewTarget | null {
  let match = pathname.match(/^\/api\/session\/([A-Za-z0-9_-]+)\/report\/html$/)
  if (match) return { sessionId: match[1], kind: 'detailed' }
  match = pathname.match(/^\/api\/session\/([A-Za-z0-9_-]+)\/detailed-report\/html$/)
  if (match) return { sessionId: match[1], kind: 'detailed' }
  match = pathname.match(/^\/api\/session\/([A-Za-z0-9_-]+)\/exploration-report\/html$/)
  if (match) return { sessionId: match[1], kind: 'exploration' }
  match = pathname.match(/^\/api\/session\/([A-Za-z0-9_-]+)\/annotation-report\/html$/)
  if (match) return { sessionId: match[1], kind: 'annotation' }
  match = pathname.match(/^\/api\/session\/([A-Za-z0-9_-]+)\/integration-report\/html$/)
  if (match) return { sessionId: match[1], kind: 'integration' }
  match = pathname.match(/^\/api\/session\/([A-Za-z0-9_-]+)\/stage-review-report\/([^/]+)\/html$/)
  if (match) {
    const reportId = decodeReportPathSegment(match[2])
    if (reportId === null) return null
    return {
      sessionId: match[1],
      kind: 'stage-review',
      reportId,
    }
  }
  match = pathname.match(/^\/api\/session\/([A-Za-z0-9_-]+)\/round-report\/([^/]+)\/html$/)
  if (match) {
    const segmentId = decodeReportPathSegment(match[2])
    if (segmentId === null) return null
    return {
      sessionId: match[1],
      kind: 'round',
      segmentId,
    }
  }
  return null
}

/** Map a server-provided report URL to a protected in-app preview route. */
export function reportPreviewRouteFromUrl(
  url: string | null | undefined,
  branchId?: string | null,
): string | null {
  const parsed = parseTrustedApiUrl(url)
  if (!parsed) return null
  const target = targetFromApiPath(parsed.pathname)
  if (!target) return null
  return reportPreviewRoute({
    ...target,
    branchId: parsed.searchParams.get('branch_id') || branchId || undefined,
  })
}

/**
 * Preserve a legitimate report link inside controlled Markdown by sending it
 * to the protected application route.  External links keep the existing
 * safeMarkdownHref policy; only same-origin report API URLs are rewritten.
 */
export function safeReportMarkdownHref(
  value: string | null | undefined,
): string | undefined {
  return reportPreviewRouteFromUrl(value) ?? safeMarkdownHref(value)
}

export function reportPreviewRoute(target: ReportPreviewTarget): string {
  const params = new URLSearchParams()
  params.set('session_id', target.sessionId)
  params.set('kind', target.kind)
  if (target.branchId) params.set('branch_id', target.branchId)
  if (target.reportId) params.set('report_id', target.reportId)
  if (target.segmentId) params.set('segment_id', target.segmentId)
  return `/report-preview?${params.toString()}`
}

export function targetFromSearchParams(
  params: URLSearchParams,
): ReportPreviewTarget | null {
  const sessionId = params.get('session_id') || ''
  const kind = params.get('kind') || ''
  if (!SESSION_ID.test(sessionId)) return null
  if (!KIND_VALUES.includes(kind as ReportPreviewKind)) return null
  const reportId = params.get('report_id') || undefined
  const segmentId = params.get('segment_id') || undefined
  if (kind === 'stage-review' && !reportId) return null
  if (kind === 'round' && !segmentId) return null
  return {
    sessionId,
    kind: kind as ReportPreviewKind,
    branchId: params.get('branch_id') || undefined,
    reportId,
    segmentId,
  }
}

export const STATIC_REPORT_CSP = [
  "default-src 'none'",
  "script-src 'none'",
  "img-src data:",
  "style-src 'unsafe-inline'",
  "font-src data:",
  "media-src data:",
  "form-action 'none'",
  "base-uri 'none'",
].join('; ')

/**
 * Fixed application-owned presentation for rebuilt legacy reports.  This is
 * deliberately authored here rather than copied from a generated report, and
 * it is attached with `textContent` so report markup can never extend it.
 */
export const STATIC_REPORT_STYLES = `
  :root { color-scheme: light; }
  * { box-sizing: border-box; }
  body {
    max-width: 1120px;
    margin: 0 auto;
    padding: 24px 32px;
    color: #1f2933;
    background: #ffffff;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    font-size: 15px;
    line-height: 1.6;
    overflow-wrap: break-word;
  }
  h1, h2, h3, h4, h5, h6 {
    margin: 1.25em 0 0.5em;
    line-height: 1.25;
    font-weight: 600;
  }
  h1 { font-size: 1.75em; padding-bottom: 0.3em; border-bottom: 1px solid #d9dee3; }
  h2 { font-size: 1.4em; }
  h3 { font-size: 1.2em; }
  h4, h5, h6 { font-size: 1em; }
  p, ul, ol, dl, blockquote, figure, pre, table { margin: 0 0 1em; }
  a[href] { color: #1d4ed8; text-decoration: underline; }
  a[href]:hover { color: #1e3a8a; }
  table { width: 100%; border-collapse: collapse; }
  th, td {
    padding: 0.45em 0.65em;
    border: 1px solid #cbd5e1;
    text-align: left;
    vertical-align: top;
  }
  th { background: #f1f5f9; font-weight: 600; }
  caption { padding: 0 0 0.4em; font-weight: 600; text-align: left; }
  figure {
    padding: 0.75em;
    border: 1px solid #dbe1e6;
    border-radius: 8px;
    background: #fafbfc;
  }
  figure img { display: block; margin: 0 auto 0.5em; }
  img { max-width: 100%; height: auto; }
  figcaption { color: #52606d; font-size: 0.92em; }
  pre {
    padding: 0.75em 0.9em;
    border: 1px solid #dbe1e6;
    border-radius: 6px;
    background: #f6f8fa;
    overflow-x: auto;
    white-space: pre-wrap;
  }
  code, kbd, samp {
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 0.92em;
  }
  :not(pre) > code { padding: 0.15em 0.35em; border-radius: 4px; background: #eef2f6; }
  blockquote {
    margin-left: 0;
    padding: 0.5em 0.9em;
    border-left: 4px solid #cbd5e1;
    color: #52606d;
  }
  hr { margin: 1.5em 0; border: 0; border-top: 1px solid #d9dee3; }
  details { margin: 0 0 1em; }
  summary { cursor: pointer; font-weight: 600; }
  sub, sup { line-height: 0; }
  math { font-size: 1.05em; }
  table figure, table pre { margin: 0; }
  .badge-high, .badge-medium, .badge-low, .badge-na {
    display: inline-block;
    padding: 0.1em 0.55em;
    border-radius: 999px;
    font-size: 0.85em;
    font-weight: 600;
  }
  .badge-high { background: #dcfce7; color: #166534; }
  .badge-medium { background: #fef3c7; color: #92400e; }
  .badge-low, .ev-failed, .evidence-failed-row, .ann-low {
    background: #fee2e2;
    color: #991b1b;
  }
  .badge-na { background: #e2e8f0; color: #334155; }
  .ev-warning { margin: 0 0 1em; padding: 0.5em 0.75em; border-radius: 6px; }
  .ev-partial, .evidence-partial-row, .ann-medium { background: #fef3c7; }
`.trim()

const ALLOWED_TAGS = new Set([
  'html', 'head', 'body',
  'div', 'span', 'p', 'br', 'hr', 'wbr',
  'h1', 'h2', 'h3', 'h4', 'h5', 'h6',
  'ul', 'ol', 'li', 'dl', 'dt', 'dd',
  'table', 'caption', 'colgroup', 'col', 'thead', 'tbody', 'tfoot',
  'tr', 'th', 'td',
  'a', 'img', 'figure', 'figcaption',
  'strong', 'b', 'em', 'i', 'u', 's', 'del', 'ins', 'mark',
  'sub', 'sup', 'small', 'code', 'pre', 'blockquote',
  'section', 'article', 'header', 'footer', 'nav', 'main', 'aside',
  'details', 'summary', 'time',
  // MathML emitted by the controlled offline math renderer.
  'math', 'semantics', 'mrow', 'mi', 'mo', 'mn', 'ms', 'mtext', 'mspace',
  'mfrac', 'msqrt', 'mroot', 'mstyle', 'merror', 'mpadded', 'mphantom',
  'munder', 'mover', 'munderover', 'msub', 'msup', 'msubsup',
  'mmultiscripts', 'mprescripts', 'none',
])

const MATHML_TAGS = new Set([
  'math', 'semantics', 'mrow', 'mi', 'mo', 'mn', 'ms', 'mtext', 'mspace',
  'mfrac', 'msqrt', 'mroot', 'mstyle', 'merror', 'mpadded', 'mphantom',
  'munder', 'mover', 'munderover', 'msub', 'msup', 'msubsup',
  'mmultiscripts', 'mprescripts', 'none',
])

// Elements that are discarded with everything they contain.  Unknown harmless
// elements are unwrapped instead, so their visible text survives.
const DROP_WITH_CONTENT = new Set([
  'title', 'style', 'script', 'noscript', 'template', 'iframe', 'frame', 'frameset',
  'object', 'embed', 'applet', 'form', 'input', 'button', 'select',
  'textarea', 'option', 'optgroup', 'link', 'base', 'meta',
  'svg', 'canvas', 'video', 'audio', 'source', 'track',
])

const GLOBAL_ATTRIBUTES = new Set([
  'class', 'id', 'title', 'lang', 'dir', 'role', 'style',
  'data-scai-math', 'data-display',
])

const TAG_ATTRIBUTES: Record<string, Set<string>> = {
  a: new Set(['href', 'download', 'rel', 'target']),
  img: new Set(['src', 'alt', 'width', 'height']),
  th: new Set(['colspan', 'rowspan', 'scope', 'headers']),
  td: new Set(['colspan', 'rowspan', 'headers']),
  ol: new Set(['start', 'type', 'reversed']),
  li: new Set(['value']),
  time: new Set(['datetime']),
  details: new Set(['open']),
  col: new Set(['span']),
  colgroup: new Set(['span']),
}

const DATA_RASTER_IMAGE = /^data:image\/(?:png|jpe?g|gif|webp|bmp|avif|tiff);base64,[a-z0-9+/=\s]+$/i

/** Only a relative report-relative path with no scheme or traversal. */
function normalizeReportAssetPath(value: string): string | null {
  const trimmed = value.trim()
  if (!trimmed || trimmed.startsWith('#') || trimmed.startsWith('/')) return null
  if (/^[a-z][a-z0-9+.-]*:/i.test(trimmed)) return null
  const withoutSuffix = trimmed.split(/[?#]/, 1)[0].replace(/^\.\//, '')
  if (!withoutSuffix || withoutSuffix.includes('\\') || withoutSuffix.includes('\0')) {
    return null
  }
  const parts = withoutSuffix.split('/')
  if (parts.some(part => part === '' || part === '.' || part === '..')) return null
  return parts.join('/')
}

/** Build a same-origin API URL for one file from the current report tree. */
export function reportAssetUrl(
  sessionId: string | null | undefined,
  relativePath: string | null | undefined,
  branchId?: string | null,
): string | null {
  if (!sessionId || !SESSION_ID.test(sessionId)) return null
  const normalized = normalizeReportAssetPath(relativePath ?? '')
  if (!normalized) return null
  const encoded = normalized.split('/').map(encodeURIComponent).join('/')
  return `${API_BASE}/session/${encodeURIComponent(sessionId)}/report/${encoded}${reportBranchQuery(branchId)}`
}

export function manifestFilename(
  value: string | null | undefined,
  sessionId: string | undefined,
  branchId: string | null | undefined,
  kind: 'figure' | 'table',
): string | null {
  const url = parseTrustedApiUrl(value)
  if (!url || !sessionId || (url.searchParams.get('branch_id') || 'main') !== (branchId || 'main')) return null
  const prefix = `/api/session/${encodeURIComponent(sessionId)}/report/${kind}/`
  if (!url.pathname.startsWith(prefix)) return null
  try {
    const name = decodeURIComponent(url.pathname.slice(prefix.length))
    return name && name !== '.' && name !== '..' && !/[\/\\?#\u0000-\u001f]/.test(name)
      ? name
      : null
  } catch {
    return null
  }
}

export interface StaticReportPreviewOptions {
  sessionId?: string
  branchId?: string | null
  allowedResources?: Iterable<string>
}

export function legacyReportResources(
  sessionId: string | undefined,
  branchId: string | null | undefined,
  figures: Array<{png_url: string; pdf_url?: string | null}>,
  tables: Array<{csv_url: string}>,
): string[] {
  const files = [
    ...figures.flatMap(f => [f.png_url, f.pdf_url].map(url => manifestFilename(url, sessionId, branchId, 'figure')))
      .filter(Boolean).map(name => `figures/${name}`),
    ...tables.map(t => manifestFilename(t.csv_url, sessionId, branchId, 'table'))
      .filter(Boolean).map(name => `tables/${name}`),
  ]
  return [...new Set(files)]
}

/**
 * The single header a report HTML response carries to name the lineage it
 * actually served.  Legacy active-lineage views resolve an omitted branch
 * server-side, so the inventory request must follow the HTML document rather
 * than assume "main".
 */
export const REPORT_BRANCH_RESPONSE_HEADER = 'X-Report-Branch-Id'

/** Decode the server's percent-encoded UTF-8 lineage header exactly once. */
export function decodeReportBranchHeader(
  value: string | null | undefined,
): string | undefined {
  if (!value || !/^[\x20-\x7e]+$/.test(value)) return undefined
  try {
    const decoded = decodeURIComponent(value)
    if (!decoded || /[\u0000-\u001f\u007f]/.test(decoded)) return undefined
    return decoded
  } catch {
    // A malformed escape is not a lineage: omit assets rather than guess.
    return undefined
  }
}

/**
 * Bind an inventory to the lineage the selected HTML actually used.
 *
 * An explicit request branch is authoritative when the response names the same
 * lineage (or names none).  If the server names a different lineage, the
 * document stays readable but no assets are bound.  With no explicit branch,
 * only a valid response header can supply the binding.
 */
export function servedReportBranch(
  explicitBranch: string | null | undefined,
  headerValue: string | null | undefined,
): string | undefined {
  const explicit = explicitBranch || undefined
  if (!headerValue) return explicit
  const served = decodeReportBranchHeader(headerValue)
  if (!served) return undefined
  if (explicit && explicit !== served) return undefined
  return explicit ?? served
}

export interface ReportResourceInventory {
  session_id?: string
  branch_id?: string
  figures?: unknown
  tables?: unknown
}

const RESOURCE_FILENAME = /^[^/\\?#\u0000-\u001f]+$/
const RESOURCE_EXTENSIONS = {
  figures: /\.(?:png|jpe?g|pdf)$/i,
  tables: /\.csv$/i,
} as const

function inventoryPaths(value: unknown, folder: keyof typeof RESOURCE_EXTENSIONS): string[] {
  if (!Array.isArray(value)) return []
  const paths: string[] = []
  for (const entry of value) {
    if (typeof entry !== 'string' || !entry) continue
    if (!RESOURCE_FILENAME.test(entry)) continue
    if (!RESOURCE_EXTENSIONS[folder].test(entry)) continue
    const path = normalizeReportAssetPath(`${folder}/${entry}`)
    if (path) paths.push(path)
  }
  return [...new Set(paths)]
}

/**
 * Turn a resources-only preview response into the exact report-relative paths
 * that the media handler can serve.  A response for another session or lineage
 * is discarded entirely: an inventory is never borrowed from a different
 * report tree.
 */
export function reportResourcePaths(
  payload: ReportResourceInventory | null | undefined,
  sessionId: string | undefined,
  branchId: string | null | undefined,
): string[] {
  if (!payload || !sessionId || payload.session_id !== sessionId) return []
  // Both sides must name the same lineage explicitly; a missing field is not
  // permission to borrow main's inventory.
  if (!branchId || typeof payload.branch_id !== 'string' || payload.branch_id !== branchId) {
    return []
  }
  return [
    ...inventoryPaths(payload.figures, 'figures'),
    ...inventoryPaths(payload.tables, 'tables'),
  ]
}

/** Lightweight inventory query for the HTML document selected for preview. */
export function reportResourcesUrlForTarget(
  target: ReportPreviewTarget,
  branchId?: string | null,
): string {
  const base = `${API_BASE}/session/${encodeURIComponent(target.sessionId)}/report/preview`
  const params = new URLSearchParams({ resources_only: '1' })
  const effectiveBranch = branchId ?? target.branchId
  if (effectiveBranch) params.set('branch_id', effectiveBranch)
  return `${base}?${params.toString()}`
}

const SAFE_STYLE_PROPERTIES = new Set([
  'color', 'background-color', 'text-align', 'font-weight', 'font-style',
  'font-size', 'line-height', 'vertical-align', 'white-space', 'border-collapse',
])

function staticStyle(value: string): string {
  return value.split(';').flatMap(rule => {
    const [property, setting, extra] = rule.trim().split(':').map(part => part.trim())
    if (extra !== undefined || !SAFE_STYLE_PROPERTIES.has(property) || !setting
        || !/^[a-z0-9#.% -]+$/i.test(setting)) return []
    return [`${property}:${setting}`]
  }).join(';')
}

type StaticReportRenderOptions = StaticReportPreviewOptions & {
  allowedResources: ReadonlySet<string>
}

function legacyResource(value: string, options: StaticReportRenderOptions): string | null {
  let path = normalizeReportAssetPath(value)
  if (!path) return null
  if (path.includes('%')) {
    try {
      const segments = path.split('/').map(decodeURIComponent)
      const decoded = segments.join('/')
      if (segments.every(part => part !== '.' && part !== '..' && RESOURCE_FILENAME.test(part))
          && options.allowedResources.has(decoded)) {
        path = decoded
      }
    } catch {
      // Historical HTML can also contain an unescaped percent in a filename.
    }
  }
  return options.allowedResources.has(path)
    ? reportAssetUrl(options.sessionId, path, options.branchId)
    : null
}

function isAllowedAttribute(tag: string, name: string): boolean {
  if (name.startsWith('on')) return false
  if (GLOBAL_ATTRIBUTES.has(name)) return true
  if (name.startsWith('aria-')) return true
  return TAG_ATTRIBUTES[tag]?.has(name) ?? false
}

function copySanitizedChildren(
  source: Node,
  target: Node,
  doc: Document,
  options: StaticReportRenderOptions,
  depth: number,
): void {
  if (depth > 100) return
  source.childNodes.forEach((child) => {
    copySanitizedNode(child, target, doc, options, depth + 1)
  })
}

function copySanitizedNode(
  node: Node,
  parent: Node,
  doc: Document,
  options: StaticReportRenderOptions,
  depth: number,
): void {
  if (depth > 100) return
  // Text
  if (node.nodeType === 3) {
    parent.appendChild(doc.createTextNode(node.nodeValue ?? ''))
    return
  }
  if (node.nodeType !== 1) return

  const element = node as Element
  const tag = element.tagName.toLowerCase()
  if (DROP_WITH_CONTENT.has(tag)) return
  if (tag === 'html' || tag === 'head' || tag === 'body') {
    copySanitizedChildren(element, parent, doc, options, depth)
    return
  }
  if (!ALLOWED_TAGS.has(tag)) {
    copySanitizedChildren(element, parent, doc, options, depth)
    return
  }

  const targetElement = MATHML_TAGS.has(tag)
    ? doc.createElementNS('http://www.w3.org/1998/Math/MathML', tag)
    : doc.createElement(tag)

  for (const attribute of Array.from(element.attributes)) {
    const name = attribute.name.toLowerCase()
    if (!isAllowedAttribute(tag, name)) continue
    if (name === 'href') {
      const value = attribute.value.trim()
      const resource = legacyResource(value, options)
      if (resource) targetElement.setAttribute('data-report-download', resource)
      else if (value.startsWith('#') || /^(?:https?:|mailto:)/i.test(value)) {
        const href = safeMarkdownHref(value)
        if (href) targetElement.setAttribute('href', href)
      }
      continue
    }
    if (name === 'src') {
      const value = attribute.value.trim()
      if (DATA_RASTER_IMAGE.test(value)) targetElement.setAttribute('src', value)
      else {
        const resource = legacyResource(value, options)
        if (resource) targetElement.setAttribute('data-report-image', resource)
      }
      continue
    }
    if (name === 'style') {
      const style = staticStyle(attribute.value)
      if (style) targetElement.setAttribute('style', style)
      continue
    }
    targetElement.setAttribute(name, attribute.value)
  }

  parent.appendChild(targetElement)
  copySanitizedChildren(element, targetElement, doc, options, depth)
}

function renderStaticMath(doc: Document): void {
  doc.querySelectorAll('[data-scai-math]').forEach((element) => {
    const tex = element.getAttribute('data-scai-math') || ''
    if (!tex) return
    try {
      element.innerHTML = katex.renderToString(tex, {
        output: 'mathml',
        throwOnError: false,
        trust: false,
        displayMode: element.getAttribute('data-display') === 'true',
      })
    } catch {
      element.textContent = `$${tex}$`
    }
  })
}

/**
 * Rebuild legacy generated HTML from parsed allowed tags and attributes.
 * Scripts, event handlers, forms, frames, external resources and unknown
 * active elements never enter the preview document; only raster data images
 * and report-relative resources from the current manifest are retained.
 */
export function prepareStaticReportHtml(
  html: string,
  options: StaticReportPreviewOptions = {},
): string {
  const template = document.createElement('template')
  template.innerHTML = html
  const source = template.content
  const target = document.implementation.createHTMLDocument(source.querySelector('title')?.textContent ?? '')
  const head = target.head
  const body = target.body

  const charset = target.createElement('meta')
  charset.setAttribute('charset', 'utf-8')
  head.appendChild(charset)
  const viewport = target.createElement('meta')
  viewport.setAttribute('name', 'viewport')
  viewport.setAttribute('content', 'width=device-width, initial-scale=1.0')
  head.appendChild(viewport)
  const policy = target.createElement('meta')
  policy.setAttribute('http-equiv', 'Content-Security-Policy')
  policy.setAttribute('content', STATIC_REPORT_CSP)
  head.appendChild(policy)

  // Application-owned styling is fixed, not derived from report content, and
  // is attached as text so nothing in the document can alter its structure.
  const styles = target.createElement('style')
  styles.textContent = STATIC_REPORT_STYLES
  head.appendChild(styles)

  // Normalize once: checking a fresh Set for every link would be quadratic.
  const scoped: StaticReportRenderOptions = {
    ...options,
    allowedResources: new Set(options.allowedResources ?? []),
  }
  copySanitizedChildren(source, body, target, scoped, 0)
  renderStaticMath(target)

  return `<!DOCTYPE html>${target.documentElement.outerHTML}`
}

/** Build the authenticated API URL for one legacy HTML preview target. */
export function reportApiUrlForTarget(target: ReportPreviewTarget): string {
  const base = `${API_BASE}/session/${encodeURIComponent(target.sessionId)}`
  let url: string
  switch (target.kind) {
    case 'exploration':
      url = `${base}/exploration-report/html`
      break
    case 'annotation':
      url = `${base}/annotation-report/html`
      break
    case 'integration':
      url = `${base}/integration-report/html`
      break
    case 'stage-review':
      url = `${base}/stage-review-report/${encodeURIComponent(target.reportId || '')}/html`
      break
    case 'round':
      url = `${base}/round-report/${encodeURIComponent(target.segmentId || '')}/html`
      break
    case 'detailed':
    default:
      url = `${base}/report/html`
      break
  }
  return `${url}${reportBranchQuery(target.branchId)}`
}

/**
 * Detailed reports have a structured JSON preview.  Other legacy report kinds
 * still expose only their frozen HTML document.
 */
export function reportPreviewJsonUrlForTarget(
  target: ReportPreviewTarget,
): string | null {
  if (target.kind !== 'detailed') return null
  const base = `${API_BASE}/session/${encodeURIComponent(target.sessionId)}`
  return `${base}/report/preview${reportBranchQuery(target.branchId)}`
}
