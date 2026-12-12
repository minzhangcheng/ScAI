import { useState } from 'react'
import { ChevronDown, ChevronRight } from 'lucide-react'

import { useTranslation } from '../../i18n/translations'
import type { TranslationKey } from '../../i18n/translations'
import { useAppStore } from '../../stores/appStore'
import type { Session } from '../../stores/appStore'
import { activePlanDoc } from '../../utils/planDocs'
import { MarkdownContent } from '../MarkdownContent'

export interface PlanPanelProps {
  session: Session
}

/** Backend `PlanDocStatus` values mapped to their translated labels. */
const PLAN_STATUS_KEYS: Record<string, TranslationKey> = {
  draft: 'planStatusDraft',
  approved: 'planStatusApproved',
  executing: 'planStatusExecuting',
  finished: 'planStatusFinished',
  superseded: 'planStatusSuperseded',
}

/** Read-only view of the plan document the backend is currently executing. */
export function PlanPanel({ session }: PlanPanelProps) {
  const language = useAppStore((state) => state.language)
  const { t } = useTranslation(language === 'zh' ? 'zh' : 'en')
  const [expanded, setExpanded] = useState(true)

  const plan = activePlanDoc(session)
  if (!plan) return null
  const statusKey = PLAN_STATUS_KEYS[plan.status]

  return (
    <div className="mt-3 rounded-xl border border-slate-200 bg-white dark:border-slate-700 dark:bg-surface-900">
      <button
        type="button"
        onClick={() => setExpanded((value) => !value)}
        aria-expanded={expanded}
        className="flex w-full items-center gap-2 px-4 py-2 text-left"
      >
        {expanded
          ? <ChevronDown className="h-4 w-4 shrink-0 text-slate-500" />
          : <ChevronRight className="h-4 w-4 shrink-0 text-slate-500" />}
        <span className="font-medium text-slate-800 dark:text-slate-100">
          {t('planPanelTitle')}
        </span>
        <span className="text-xs text-slate-500 dark:text-slate-400">{plan.key}</span>
        <span
          data-testid="plan-status"
          className="rounded border border-slate-300 px-1.5 py-0.5 text-xs text-slate-500 dark:border-slate-600 dark:text-slate-400"
        >
          {statusKey ? t(statusKey) : plan.status}
        </span>
        <span className="ml-auto text-xs text-slate-500 dark:text-slate-400">
          {t('planPanelProgress', { done: plan.done, total: plan.total })}
        </span>
      </button>
      {expanded && (
        <div className="border-t border-slate-200 px-4 pb-4 pt-3 dark:border-slate-700">
          <MarkdownContent content={plan.markdown} />
        </div>
      )}
    </div>
  )
}
