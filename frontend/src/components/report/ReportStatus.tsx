import { AlertCircle, FileText, Loader2, RefreshCw } from 'lucide-react'

import { LegacyReportFrame } from './LegacyReportFrame'
import { legacyReportResources } from '../../utils/reportPreview'
import { StructuredReport } from './StructuredReport'
import type { ReportAppendix, ReportController } from './useReportController'

interface ReportStatusProps {
  controller: ReportController
}

export function reportAppendixResources(appendix: ReportAppendix | undefined): string[] {
  const related = appendix?.related_reports
  return [
    ...(related?.annotation_record ? [related.annotation_record] : []),
    ...(related?.direction_records ?? []).map(entry => entry.filename),
    ...(related?.stage_reports ?? []).map(entry => entry.filename),
    ...(related?.round_reports ?? []).map(entry => entry.filename),
    ...(related?.plan_files ?? []).map(entry => entry.filename),
    ...(related?.integration_report ? [related.integration_report] : []),
    ...(appendix?.notebook_filename ? [appendix.notebook_filename] : []),
    ...(appendix?.literature_report ? [appendix.literature_report] : []),
  ].filter((value): value is string => Boolean(value))
}
export function ReportStatus({ controller }: ReportStatusProps) {
  const {
    currentSession, error, generateReport, generating, language, legacyReadOnly, loading, preview, report,
  } = controller
  const currentBranch = currentSession?.restoreBranchId || 'main'
  const branchMatches = (value: string | null | undefined) => (
    value === undefined ? true : (value || 'main') === currentBranch
  )
  const previewMatchesOwner = !currentSession
    || !preview
    || !preview.session_id
    || (preview.session_id === currentSession.id
      && branchMatches(preview.branch_id ?? preview.report?.branch_id))
  const activePreview = previewMatchesOwner ? preview : null
  const reportMatchesOwner = !currentSession
    || !report
    || !report.session_id
    || (report.session_id === currentSession.id && branchMatches(report.branch_id))
  const activeReport = reportMatchesOwner ? report : null
  const previewHtml = activePreview?.has_html ? activePreview.html_content : null
  const previewReport = activePreview?.report ?? null
  const reportedStructured = previewReport
    && (
      (previewReport.sections?.length ?? 0) > 0
      || previewReport.title
      || previewReport.abstract
      || previewReport.conclusions
    )
    ? previewReport
    : null
  const structuredFallback = activeReport
    && (
      (activeReport.sections?.length ?? 0) > 0
      || activeReport.abstract
      || activeReport.conclusions
    )
    ? activeReport
    : null
  const structuredReport = reportedStructured
    ?? (!activePreview?.has_html ? structuredFallback : null)
  const appendix = previewReport?.appendix
  const allowedResources = [
    ...legacyReportResources(activePreview?.session_id, currentSession?.restoreBranchId, activePreview?.figures ?? [], activePreview?.tables ?? []),
    ...reportAppendixResources(appendix),
  ]
  return (
      <div className="flex-1 flex flex-col min-h-0">
        {loading ? (
          <div className="flex-1 flex items-center justify-center">
            <Loader2 className="w-8 h-8 animate-spin text-accent-600" />
          </div>
        ) : error ? (
          <div className="flex-1 overflow-auto p-4">
            <div className="bg-red-50 border border-red-200 rounded-xl p-4 text-red-700">
              <div className="flex items-center gap-2">
                <AlertCircle className="w-5 h-5" />
                <span>{error}</span>
              </div>
            </div>
          </div>
        ) : (
          (!activeReport && !structuredReport && !previewHtml)
          || activeReport?.status === 'pending'
        ) ? (
          <div className="flex-1 flex flex-col items-center justify-center text-slate-500">
            <FileText className="w-16 h-16 mb-4 opacity-50" />
            <p className="text-lg mb-2">
              {language === 'zh' ? '详细报告尚未生成' : 'Detailed report not yet generated'}
            </p>
            <p className="text-sm mb-4">
              {language === 'zh'
                ? '报告可能正在生成中，或者生成过程中出现了问题'
                : 'Report may be generating, or there was an issue during generation'}
            </p>
            <button
              data-testid="report-generate"
              onClick={generateReport}
              disabled={generating || legacyReadOnly}
              className="flex items-center gap-1.5 px-4 py-2 text-sm bg-accent-600 text-white rounded-lg hover:bg-accent-700 disabled:opacity-50"
            >
              {generating ? (
                <Loader2 className="w-4 h-4 animate-spin" />
              ) : (
                <RefreshCw className="w-4 h-4" />
              )}
              {generating
                ? (language === 'zh' ? '生成中...' : 'Generating...')
                : (language === 'zh' ? '生成报告' : 'Generate Report')}
            </button>
          </div>
        ) : activeReport && activeReport.status === 'generating' ? (
          <div className="flex-1 flex flex-col items-center justify-center text-slate-500">
            <Loader2 className="w-16 h-16 mb-4 animate-spin text-accent-500" />
            <p className="text-lg mb-2">
              {language === 'zh' ? '正在生成详细报告...' : 'Generating detailed report...'}
            </p>
            <p className="text-sm text-accent-600">
              {activeReport.current_step || (language === 'zh' ? '准备中...' : 'Preparing...')}
            </p>
            {activeReport.progress > 0 && (
              <div className="w-64 mt-4">
                <div className="w-full h-2 bg-slate-200 rounded-full overflow-hidden">
                  <div
                    className="h-full bg-accent-600 transition-all duration-300"
                    style={{ width: `${activeReport.progress}%` }}
                  />
                </div>
                <p className="text-xs text-center mt-1">{Math.round(activeReport.progress)}%</p>
              </div>
            )}
          </div>
        ) : structuredReport ? (
          // Prefer the persisted structured report.  Its text goes through the
          // controlled Markdown/math renderer and its resources are resolved
          // through this session/branch's preview manifest.
          <div className="flex-1 overflow-auto">
            <StructuredReport
              report={structuredReport}
              figures={activePreview?.figures ?? []}
              tables={activePreview?.tables ?? []}
              sessionId={activePreview?.session_id}
              branchId={currentSession?.restoreBranchId}
              language={language}
            />
          </div>
        ) : previewHtml ? (
          // Legacy generated HTML is untrusted markup: never point an iframe at
          // the API URL (it would omit Authorization and could execute
          // scripts).  Rebuild it from parsed allowed tags/attributes inside a
          // fully sandboxed static frame with a restrictive CSP.
          <LegacyReportFrame html={previewHtml} title="Report" sessionId={activePreview?.session_id}
            branchId={currentSession?.restoreBranchId} resources={allowedResources} />
        ) : (
          // Report record exists but the rendered HTML is not available
          <div className="flex-1 flex flex-col items-center justify-center text-slate-500 p-4 text-center">
            <FileText className="w-16 h-16 mb-4 opacity-50" />
            <p className="text-lg mb-2">
              {language === 'zh' ? 'HTML 报告暂不可用' : 'HTML report not available'}
            </p>
            <p className="text-sm mb-4">
              {language === 'zh'
                ? '报告记录已存在，但渲染后的 HTML 文件缺失，请尝试重新生成。'
                : 'A report record exists, but the rendered HTML file is missing. Try regenerating.'}
            </p>
            <button
              data-testid="report-generate"
              onClick={generateReport}
              disabled={generating || legacyReadOnly}
              className="flex items-center gap-1.5 px-4 py-2 text-sm bg-accent-600 text-white rounded-lg hover:bg-accent-700 disabled:opacity-50"
            >
              {generating ? (
                <Loader2 className="w-4 h-4 animate-spin" />
              ) : (
                <RefreshCw className="w-4 h-4" />
              )}
              {generating
                ? (language === 'zh' ? '生成中...' : 'Generating...')
                : (language === 'zh' ? '重新生成' : 'Regenerate')}
            </button>
          </div>
        )}
      </div>

  )
}
