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
  reportResourcePaths,
  reportResourcesUrlForTarget,
  REPORT_BRANCH_RESPONSE_HEADER,
  servedReportBranch,
  targetFromSearchParams,
  type ReportPreviewTarget,
  type ReportResourceInventory,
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
  const [assetResources, setAssetResources] = useState<string[]>([])
  const [assetBranch, setAssetBranch] = useState<string | undefined>(undefined)
  const [error, setError] = useState<string | null>(null)
  const [downloadError, setDownloadError] = useState<string | null>(null)
  const [loading, setLoading] = useState(Boolean(apiUrl))

  useEffect(() => {
    if (!apiUrl || !target || !isTrustedApiUrl(apiUrl)) {
      setLoading(false)
      setError('Report preview target is not permitted.')
      return
    }
    const reportTarget = target
    let active = true
    const controller = new AbortController()
    setLoading(true)
    setError(null)
    setDownloadError(null)
    setHtml(null)
    setPayload(null)
    setAssetResources([])
    setAssetBranch(undefined)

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
        if (data.session_id && data.session_id !== reportTarget.sessionId) {
          throw new Error('Report preview does not belong to this session')
        }
        const publishedBranch = data.branch_id ?? data.report?.branch_id
        if (publishedBranch && publishedBranch !== (reportTarget.branchId || 'main')) {
          throw new Error('Report preview does not belong to this branch')
        }
        setPayload(data)
        setHtml(data.html_content ?? null)
        // Bind assets only to a lineage the authorized response named.
        setAssetBranch(publishedBranch ?? reportTarget.branchId)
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

      // An explicit branch is authoritative only when the response agrees;
      // otherwise follow the lineage the server says it used for this exact
      // HTML document.  If neither exists, leave the report readable and omit
      // every optional asset.
      const served = servedReportBranch(
        reportTarget.branchId,
        response.headers.get(REPORT_BRANCH_RESPONSE_HEADER),
      )
      setHtml(content)
      setAssetBranch(served)
      // HTML delivery is complete; the optional inventory must never hold the
      // readable document behind a spinner if its request is slow or fails.
      setLoading(false)
      if (!served) return

      try {
        const inventoryUrl = reportResourcesUrlForTarget(reportTarget, served)
        const inventoryResponse = await fetch(inventoryUrl, {
          headers: authHeadersForUrl(inventoryUrl),
          credentials: 'same-origin',
          signal: controller.signal,
        })
        if (!inventoryResponse.ok || !active) return
        const inventory = await inventoryResponse.json() as ReportResourceInventory
        if (!active) return
        setAssetResources(reportResourcePaths(inventory, reportTarget.sessionId, served))
      } catch {
        // HTML delivery and the optional inventory are separate failures; the
        // report text remains usable when the list is unavailable.
      }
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
  // Related-report links are only safe once the response named the lineage.
  const structuredForRender = structuredReport && !assetBranch
    ? { ...structuredReport, appendix: undefined }
    : structuredReport
  const htmlResources = assetBranch
    ? [...previewResources(payload, assetBranch), ...assetResources]
    : assetResources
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
      ) : structuredForRender ? (
        <div className="min-h-0 flex-1 overflow-auto bg-white dark:bg-surface-900">
          <StructuredReport
            report={structuredForRender}
            figures={assetBranch ? payload?.figures ?? [] : []}
            tables={assetBranch ? payload?.tables ?? [] : []}
            sessionId={target?.sessionId}
            branchId={assetBranch}
            language="en"
          />
        </div>
      ) : html ? (
        <LegacyReportFrame key={apiUrl} html={html} title="Report preview"
          sessionId={target?.sessionId} branchId={assetBranch}
          resources={htmlResources} />
      ) : null}
    </div>
  )
}
