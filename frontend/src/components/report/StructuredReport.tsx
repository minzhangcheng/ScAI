import { useMemo, type ReactNode } from 'react'
import { Download, FileText, Table2 } from 'lucide-react'

import { useAuthorizedObjectUrl } from '../../hooks/useAuthorizedObjectUrl'
import { fetchAndDownload } from '../../utils/download'
import { manifestFilename, reportAssetUrl } from '../../utils/reportPreview'
import { MarkdownContent } from '../MarkdownContent'

export interface ReportFigureManifestEntry {
  name: string
  png_url: string
  pdf_url?: string | null
}

export interface ReportTableManifestEntry {
  name: string
  csv_url: string
}

export interface StructuredReportFigure {
  filename?: string
  name?: string
  description?: string
  columns?: string[]
}

export interface StructuredReportTable {
  filename?: string
  name?: string
  description?: string
  columns?: string[]
}

export interface StructuredReportSection {
  id?: string
  title?: string
  content?: string
}

interface RelatedReportEntry {
  filename?: string
  label?: string
}

export interface StructuredReportAppendix {
  related_reports?: {
    annotation_record?: string | null
    direction_records?: RelatedReportEntry[]
    stage_reports?: RelatedReportEntry[]
    round_reports?: RelatedReportEntry[]
    integration_report?: string | null
  }
  notebook_filename?: string
  literature_report?: string
}

export interface StructuredReportData {
  title?: string
  abstract?: string
  conclusions?: string
  branch_id?: string | null
  generated_at?: string
  sections?: StructuredReportSection[]
  figures?: StructuredReportFigure[]
  tables?: StructuredReportTable[]
  appendix?: StructuredReportAppendix
}

interface StructuredReportProps {
  report: StructuredReportData
  figures?: ReportFigureManifestEntry[]
  tables?: ReportTableManifestEntry[]
  sessionId?: string
  branchId?: string | null
  language?: string
}

const REPORT_MARKER = /\[(FIGURE|TABLE):\s*([^\]]+)\](?:\s*\[(?:FIGURE|TABLE)_CAPTION:\s*([^\]]*)\])?/gi

function baseName(value: string | null | undefined): string {
  return typeof value === 'string'
    ? value.replace(/\\/g, '/').split('/').pop() || ''
    : ''
}

function alternateImageName(name: string): string {
  const dot = name.lastIndexOf('.')
  if (dot < 0) return name
  const stem = name.slice(0, dot)
  const extension = name.slice(dot + 1).toLowerCase()
  if (extension === 'jpg' || extension === 'jpeg') return `${stem}.png`
  return `${stem}.jpg`
}

function findFigure(
  figures: ReportFigureManifestEntry[],
  written: string,
): ReportFigureManifestEntry | null {
  const wanted = baseName(written.trim())
  if (!wanted) return null
  const exact = figures.find((entry) => entry.name === wanted)
  if (exact) return exact
  const alternates = figures.filter((entry) => entry.name === alternateImageName(wanted))
  return alternates.length === 1 ? alternates[0] : null
}

function findTable(
  tables: ReportTableManifestEntry[],
  written: string,
): ReportTableManifestEntry | null {
  const wanted = baseName(written.trim())
  if (!wanted) return null
  for (const entry of tables) {
    if (!entry || typeof entry.name !== 'string') continue
    if (baseName(entry.name) === wanted) return entry
  }
  return null
}

function downloadName(name: string, fallbackExtension: string): string {
  const safe = baseName(name).replace(/[\r\n"]/g, '_')
  if (safe) return safe
  return `download${fallbackExtension}`
}

function StructuredFigure({
  caption,
  figure,
  ownerKey,
}: {
  caption: string
  figure: ReportFigureManifestEntry
  ownerKey: string | null
}) {
  const pngUrl = figure.png_url
  const pdfUrl = figure.pdf_url || null
  const objectUrl = useAuthorizedObjectUrl(pngUrl, ownerKey)
  const name = baseName(figure.name)

  const download = (url: string | null, extension: string) => {
    if (!url) return
    void fetchAndDownload(url, extension === '.pdf' ? name.replace(/\.[^.]+$/, '.pdf') : name).catch((error) => {
      console.error('Failed to download report figure:', error)
    })
  }

  return (
    <figure className="my-4 overflow-hidden rounded-xl border border-slate-200 dark:border-slate-700">
      <div className="flex min-h-24 items-center justify-center bg-slate-50 p-3 dark:bg-slate-800">
        {objectUrl ? (
          <img
            src={objectUrl}
            alt={name}
            className="max-h-[32rem] max-w-full object-contain"
          />
        ) : (
          <div className="flex items-center gap-2 py-6 text-sm text-slate-400">
            <FileText className="h-5 w-5" />
            {name}
          </div>
        )}
      </div>
      <figcaption className="space-y-2 p-3 text-sm text-slate-600 dark:text-slate-300">
        <div className="font-medium text-slate-800 dark:text-slate-100">{name}</div>
        {caption && <p className="whitespace-pre-wrap">{caption}</p>}
        <div className="flex flex-wrap gap-2">
          <button
            type="button"
            onClick={() => download(pngUrl, '.png')}
            disabled={!pngUrl}
            className="inline-flex items-center gap-1 rounded-md bg-slate-100 px-2 py-1 text-xs text-slate-700 disabled:opacity-50 dark:bg-slate-800 dark:text-slate-200"
          >
            <Download className="h-3 w-3" />
            Image
          </button>
          {pdfUrl && (
            <button
              type="button"
              onClick={() => download(pdfUrl, '.pdf')}
              className="inline-flex items-center gap-1 rounded-md bg-violet-100 px-2 py-1 text-xs text-violet-700 dark:bg-violet-900/60 dark:text-violet-200"
            >
              <Download className="h-3 w-3" />
              PDF
            </button>
          )}
        </div>
      </figcaption>
    </figure>
  )
}

function StructuredTable({
  caption,
  table,
}: {
  caption: string
  table: ReportTableManifestEntry
}) {
  const csvUrl = table.csv_url
  const name = baseName(table.name)
  return (
    <div className="my-4 overflow-hidden rounded-xl border border-slate-200 dark:border-slate-700">
      <div className="flex items-center justify-between gap-3 bg-slate-50 p-3 dark:bg-slate-800">
        <div className="flex min-w-0 items-center gap-2">
          <Table2 className="h-4 w-4 shrink-0 text-slate-500" />
          <span className="truncate font-medium text-slate-800 dark:text-slate-100">
            {name}
          </span>
        </div>
        <button
          type="button"
          onClick={() => {
            if (!csvUrl) return
            void fetchAndDownload(csvUrl, downloadName(name, '.csv')).catch((error) => {
              console.error('Failed to download report table:', error)
            })
          }}
          disabled={!csvUrl}
          className="inline-flex shrink-0 items-center gap-1 rounded-md bg-emerald-100 px-2 py-1 text-xs text-emerald-700 disabled:opacity-50 dark:bg-emerald-900/60 dark:text-emerald-200"
        >
          <Download className="h-3 w-3" />
          CSV
        </button>
      </div>
      {caption && (
        <p className="whitespace-pre-wrap p-3 text-sm text-slate-600 dark:text-slate-300">
          {caption}
        </p>
      )}
    </div>
  )
}

function appendixEntries(appendix: StructuredReportAppendix | undefined) {
  const related = appendix?.related_reports
  const entries: Array<{ label: string; path: string }> = []
  const push = (path: string | null | undefined, label: string) => {
    if (path) entries.push({ path, label })
  }
  push(related?.annotation_record, 'Cell Annotation Record')
  for (const record of related?.direction_records ?? []) {
    push(record.filename, `Direction Selection Record${record.label ? ` — ${record.label}` : ''}`)
  }
  for (const record of related?.stage_reports ?? []) {
    push(record.filename, record.label || 'Stage Report')
  }
  for (const record of related?.round_reports ?? []) {
    push(record.filename, record.label || 'Round Report')
  }
  push(related?.integration_report, 'Integration Report')
  push(appendix?.notebook_filename, 'Analysis Notebook (.ipynb)')
  push(appendix?.literature_report, 'Literature Report')
  return entries
}

function ReportDownloads({
  appendix,
  branchId,
  sessionId,
}: {
  appendix: StructuredReportAppendix | undefined
  branchId?: string | null
  sessionId?: string
}) {
  const downloads = appendixEntries(appendix)
    .map((entry) => ({
      ...entry,
      url: reportAssetUrl(sessionId, entry.path, branchId),
    }))
    .filter((entry): entry is { label: string; path: string; url: string } => Boolean(entry.url))

  if (downloads.length === 0) return null
  return (
    <section className="mt-6 rounded-xl border border-slate-200 p-4 dark:border-slate-700">
      <h2 className="mb-2 text-lg font-semibold text-slate-800 dark:text-slate-100">
        Related reports &amp; downloads
      </h2>
      <ul className="space-y-1 text-sm">
        {downloads.map((entry) => (
          <li key={`${entry.label}:${entry.path}`}>
            <button
              type="button"
              className="text-accent-700 underline hover:text-accent-800 dark:text-accent-300"
              onClick={() => {
                void fetchAndDownload(
                  entry.url,
                  downloadName(entry.path, ''),
                ).catch((error) => {
                  console.error('Failed to download related report:', error)
                })
              }}
            >
              {entry.label}
            </button>
          </li>
        ))}
      </ul>
    </section>
  )
}

function renderContent(
  content: string,
  figures: ReportFigureManifestEntry[],
  tables: ReportTableManifestEntry[],
  placed: Set<string>,
  ownerKey: string | null,
): ReactNode[] {
  const blocks: ReactNode[] = []
  const marker = new RegExp(REPORT_MARKER.source, 'gi')
  let cursor = 0
  let figureIndex = 0
  let match: RegExpExecArray | null
  while ((match = marker.exec(content)) !== null) {
    const start = match.index
    if (start > cursor) {
      blocks.push(
        <MarkdownContent key={`text-${cursor}`} content={content.slice(cursor, start)} />,
      )
    }
    const kind = (match[1] || '').toUpperCase()
    const written = (match[2] || '').trim()
    const caption = (match[3] || '').trim()
    if (kind === 'FIGURE') {
      const figure = findFigure(figures, written)
      if (figure) {
        const key = `figure:${baseName(figure.name)}`
        if (!placed.has(key)) {
          placed.add(key)
          blocks.push(
            <StructuredFigure
              key={`${key}:${figureIndex}`}
              caption={caption}
              figure={figure}
              ownerKey={ownerKey}
            />,
          )
          figureIndex += 1
        }
      }
    } else {
      const table = findTable(tables, written)
      if (table) {
        const key = `table:${baseName(table.name)}`
        if (!placed.has(key)) {
          placed.add(key)
          blocks.push(
            <StructuredTable
              key={key}
              caption={caption}
              table={table}
            />,
          )
        }
      }
    }
    cursor = start + match[0].length
  }
  if (cursor < content.length) {
    blocks.push(
      <MarkdownContent key={`text-${cursor}`} content={content.slice(cursor)} />,
    )
  }
  if (blocks.length === 0 && content) {
    blocks.push(<MarkdownContent key="text-all" content={content} />)
  }
  return blocks
}

/**
 * Render the structured report JSON that the generator already persists.
 * Markdown/math use the same controlled renderer as the rest of the app, and
 * every figure/table resource is resolved through the current preview
 * manifest rather than through a model-authored URL.
 */
export function StructuredReport({
  report,
  figures = [],
  tables = [],
  sessionId,
  branchId,
  language,
}: StructuredReportProps) {
  const ownerKey = sessionId ? `${sessionId}|${branchId ?? ''}` : null
  const sections = useMemo(
    () => (Array.isArray(report.sections) ? report.sections : []),
    [report.sections],
  )
  const rendered = useMemo(() => {
    const placed = new Set<string>()
    const scopedFigures = figures.flatMap((entry) => {
      const name = manifestFilename(entry?.png_url, sessionId, branchId, 'figure')
      if (!name) return []
      const pdfUrl = manifestFilename(entry.pdf_url, sessionId, branchId, 'figure') ? entry.pdf_url : null
      return [{ ...entry, name, pdf_url: pdfUrl }]
    })
    const scopedTables = tables.flatMap((entry) => {
      const name = manifestFilename(entry?.csv_url, sessionId, branchId, 'table')
      return name ? [{ ...entry, name }] : []
    })
    const renderedSections = sections.map((section, index) => {
      const id = typeof section.id === 'string' && section.id ? section.id : `section-${index}`
      return (
        <section key={id} id={id} className="mt-6">
          {section.title && (
            <h2 className="mb-2 font-display text-xl font-semibold text-slate-900 dark:text-slate-100">
              {section.title}
            </h2>
          )}
          <div className="text-sm text-slate-700 dark:text-slate-200">
            {renderContent(
              section.content || '',
              scopedFigures,
              scopedTables,
              placed,
              ownerKey,
            )}
          </div>
        </section>
      )
    })
    const unplacedFigures = scopedFigures.filter((figure) => {
      const name = baseName(figure.name)
      return Boolean(name)
        && !name.startsWith('graphic_abstract.')
        && !placed.has(`figure:${name}`)
    })
    const unplacedTables = scopedTables.filter((table) => (
      !placed.has(`table:${baseName(table.name)}`)
    ))
    return { renderedSections, unplacedFigures, unplacedTables }
  }, [branchId, figures, ownerKey, sections, sessionId, tables])

  const hasContent = Boolean(
    report.title
    || report.abstract
    || report.conclusions
    || sections.length
    || report.figures?.length
    || report.tables?.length,
  )
  if (!hasContent) return null

  return (
    <article className="mx-auto max-w-4xl p-4 text-slate-800 dark:text-slate-100">
      {report.title && (
        <header className="mb-4 border-b border-slate-200 pb-3 dark:border-slate-700">
          <h1 className="font-display text-2xl font-semibold">{report.title}</h1>
          {report.generated_at && (
            <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">
              {language === 'zh' ? '生成时间：' : 'Generated: '}
              {new Date(report.generated_at).toLocaleString()}
            </p>
          )}
        </header>
      )}
      {report.abstract && (
        <section className="mt-4">
          <h2 className="mb-2 font-display text-xl font-semibold">
            {language === 'zh' ? '摘要' : 'Abstract'}
          </h2>
          <MarkdownContent content={report.abstract} />
        </section>
      )}
      {rendered.renderedSections}
      {rendered.unplacedFigures.length > 0 && (
        <section className="mt-6">
          <h2 className="mb-2 font-display text-xl font-semibold">
            {language === 'zh' ? '补充图' : 'Supplementary Figures'}
          </h2>
          {rendered.unplacedFigures.map((figure) => (
            <StructuredFigure
              key={`supplementary:${baseName(figure.name)}`}
              caption=""
              figure={figure}
              ownerKey={ownerKey}
            />
          ))}
        </section>
      )}
      {rendered.unplacedTables.length > 0 && (
        <section className="mt-6">
          <h2 className="mb-2 font-display text-xl font-semibold">
            {language === 'zh' ? '补充数据表' : 'Supplementary Data Tables'}
          </h2>
          {rendered.unplacedTables.map((table) => (
            <StructuredTable
              key={`supplementary:${baseName(table.name)}`}
              caption=""
              table={table}
            />
          ))}
        </section>
      )}
      {report.conclusions && (
        <section className="mt-6">
          <h2 className="mb-2 font-display text-xl font-semibold">
            {language === 'zh' ? '结论' : 'Conclusions'}
          </h2>
          <MarkdownContent content={report.conclusions} />
        </section>
      )}
      <ReportDownloads
        appendix={report.appendix}
        branchId={branchId}
        sessionId={sessionId}
      />
    </article>
  )
}
