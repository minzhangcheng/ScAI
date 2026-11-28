import { useEffect, useState } from 'react'
import { Download, FileText, Loader2 } from 'lucide-react'
import { useSearchParams } from 'react-router-dom'

import { authHeadersForUrl } from '../hooks/useApi'
import {
  StructuredReport,
  type ReportFigureManifestEntry,
  type ReportTableManifestEntry,
  type StructuredReportData,
} from '../components/report/StructuredReport'
import { LegacyReportFrame } from '../components/report/LegacyReportFrame'
import { fetchAndDownload } from '../utils/download'
import {
  legacyReportResources,
  reportApiUrlForTarget,
  reportPreviewJsonUrlForTarget,
  targetFromSearchParams,
  type ReportPreviewTarget,
} from '../utils/reportPreview'
import { isTrustedApiUrl } from '../utils/urlSafety'

interface ReportPreviewPayload {
  branch_id?: string
  session_id?: string
  report?: StructuredReportData | null
  html_content?: string | null
  figures?: ReportFigureManifestEntry[]
  tables?: ReportTableManifestEntry[]
  has_html?: boolean
}

function previewFilename(target: ReportPreviewTarget): string {
  switch (target.kind) {
    case 'exploration':
      return 'exploration_report.html'
    case 'annotation':
      return 'annotation_context_report.html'
    case 'integration':
      return 'integration_report.html'
    case 'stage-review':
      return 'stage_review_report.html'
    case 'round':
      return 'round_report.html'
    case 'detailed':
    default:
      return 'report.html'
  }
}

function previewResources(payload: ReportPreviewPayload | null, branchId?: string): string[] {
  const appendix = payload?.report?.appendix
  const related = appendix?.related_reports
  return [
    ...legacyReportResources(payload?.session_id, branchId, payload?.figures ?? [], payload?.tables ?? []),
    ...(related?.annotation_record ? [related.annotation_record] : []),
    ...(related?.direction_records ?? []).map(entry => entry.filename),
    ...(related?.stage_reports ?? []).map(entry => entry.filename),
    ...(related?.round_reports ?? []).map(entry => entry.filename),
    ...(related?.integration_report ? [related.integration_report] : []),
    ...(appendix?.notebook_filename ? [appendix.notebook_filename] : []),
    ...(appendix?.literature_report ? [appendix.literature_report] : []),
  ].filter((value): value is string => Boolean(value))
}

export function ReportPreview() {
  const [searchParams] = useSearchParams()
  return <ReportPreviewBody key={searchParams.toString()} params={searchParams} />
}

function ReportPreviewBody({ params }: { params: URLSearchParams }) {
  const target = targetFromSearchParams(params)
  const apiUrl = target ? reportApiUrlForTarget(target) : null
  const previewUrl = target ? reportPreviewJsonUrlForTarget(target) : null
  const [payload, setPayload] = useState<ReportPreviewPayload | null>(null)
  const [html, setHtml] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [downloadError, setDownloadError] = useState<string | null>(null)
  const [loading, setLoading] = useState(Boolean(apiUrl))

  useEffect(() => {
    if (!apiUrl || !isTrustedApiUrl(apiUrl)) {
      setLoading(false)
      setError('Report preview target is not permitted.')
      return
    }
    let active = true
    const controller = new AbortController()
    setLoading(true)
    setError(null)
    setDownloadError(null)
    setHtml(null)
    setPayload(null)

    const load = async () => {
      if (previewUrl) {
        const response = await fetch(previewUrl, {
          headers: authHeadersForUrl(previewUrl),
          credentials: 'same-origin',
          signal: controller.signal,
        })
        if (!response.ok) {
          throw new Error(`Report request failed (${response.status})`)
        }
        const data = await response.json() as ReportPreviewPayload
        if (!active) return
        if (data.session_id && data.session_id !== target?.sessionId) {
          throw new Error('Report preview does not belong to this session')
        }
        const publishedBranch = data.branch_id ?? data.report?.branch_id
        if (publishedBranch && publishedBranch !== (target?.branchId || 'main')) {
          throw new Error('Report preview does not belong to this branch')
        }
        setPayload(data)
        setHtml(data.html_content ?? null)
        if (!data.report && !data.html_content) {
          throw new Error('Report preview is not available.')
        }
        return
      }

      const response = await fetch(apiUrl, {
        headers: authHeadersForUrl(apiUrl),
        credentials: 'same-origin',
        signal: controller.signal,
      })
      if (!response.ok) {
        throw new Error(`Report request failed (${response.status})`)
      }
      const content = await response.text()
      if (!active) return
      setHtml(content)
    }

    void load()
      .catch((reason: unknown) => {
        if (!active) return
        if (reason instanceof DOMException && reason.name === 'AbortError') return
        setError(reason instanceof Error ? reason.message : 'Report preview failed.')
      })
      .finally(() => {
        if (active) setLoading(false)
      })

    return () => {
      active = false
      controller.abort()
    }
  }, [apiUrl, previewUrl])

  const download = () => {
    if (!target || !apiUrl || !isTrustedApiUrl(apiUrl)) return
    void fetchAndDownload(apiUrl, previewFilename(target), {
      preferResponseFilename: true,
    }).catch((reason: unknown) => {
      setDownloadError(reason instanceof Error ? reason.message : 'Report download failed.')
    })
  }

  const structuredReport = payload?.report
    && (
      (payload.report.sections?.length ?? 0) > 0
      || payload.report.title
      || payload.report.abstract
      || payload.report.conclusions
    )
    ? payload.report
    : null
  return (
    <div className="flex h-screen flex-col bg-surface-50 dark:bg-surface-950">
      <header className="flex items-center justify-between border-b border-slate-200 bg-white px-4 py-3 dark:border-slate-700 dark:bg-surface-900">
        <div className="flex items-center gap-2">
          <FileText className="h-5 w-5 text-accent-600" />
          <h1 className="font-display text-base font-semibold text-slate-900 dark:text-slate-100">
            Report preview
          </h1>
        </div>
        <button
          type="button"
          onClick={download}
          disabled={!target || loading}
          className="flex items-center gap-2 rounded-lg bg-accent-600 px-3 py-1.5 text-sm font-medium text-white hover:bg-accent-700 disabled:opacity-50"
        >
          <Download className="h-4 w-4" />
          Download HTML
        </button>
      </header>

      {downloadError && (
        <div role="alert" className="border-b border-red-200 bg-red-50 px-4 py-2 text-sm text-red-700">
          {downloadError}
        </div>
      )}

      {loading ? (
        <div className="flex flex-1 items-center justify-center text-slate-500">
          <Loader2 className="mr-2 h-5 w-5 animate-spin" />
          Loading report...
        </div>
      ) : error ? (
        <div className="flex flex-1 items-center justify-center p-6 text-center text-red-600">
          <p role="alert">{error}</p>
        </div>
      ) : structuredReport ? (
        <div className="min-h-0 flex-1 overflow-auto bg-white dark:bg-surface-900">
          <StructuredReport
            report={structuredReport}
            figures={payload?.figures ?? []}
            tables={payload?.tables ?? []}
            sessionId={target?.sessionId}
            branchId={target?.branchId}
            language="en"
          />
        </div>
      ) : html ? (
        <LegacyReportFrame key={apiUrl} html={html} title="Report preview"
          sessionId={target?.sessionId} branchId={target?.branchId}
          resources={previewResources(payload, target?.branchId)} />
      ) : null}
    </div>
  )
}
