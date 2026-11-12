import type { EscalationRequest } from '../../stores/domain'
import { gateLabel } from '../../utils/escalations'

interface Props {
  escalation: EscalationRequest
  language?: 'en' | 'zh'
  countdown?: number
}

const CATEGORY_LABEL: Record<string, string> = {
  hard: 'Host hard trigger',
  authority: 'Authority required',
  judgement: 'Co-PI judgement',
}

export function EscalationBanner({ escalation, language = 'en', countdown }: Props) {
  const zh = language === 'zh'
  const question = escalation.question
  const recommended = question.recommended
  const recommendedOption = recommended != null
    ? question.options[recommended]
    : undefined
  return (
    <div className="rounded-xl border border-amber-300 bg-amber-50 px-4 py-3 text-sm dark:border-amber-700 dark:bg-amber-950/40">
      <div className="flex flex-wrap items-center gap-2">
        <span className="rounded-full bg-amber-200 px-2 py-0.5 text-xs font-semibold text-amber-900 dark:bg-amber-800 dark:text-amber-100">
          {zh ? '需要您决定' : 'Needs your decision'}
        </span>
        <span className="text-xs text-amber-800 dark:text-amber-200">
          {gateLabel(escalation.gate || '')} · {CATEGORY_LABEL[escalation.category] || escalation.category}
        </span>
        {escalation.hardTrigger && (
          <span className="text-xs text-amber-800 dark:text-amber-200">
            {escalation.hardTrigger.replace(/_/g, ' ')}
          </span>
        )}
        {countdown != null && countdown >= 0 && escalation.deadlineAt && (
          <span className="ml-auto font-mono text-xs text-amber-900 dark:text-amber-100">
            {Math.floor(countdown / 60)}:{String(countdown % 60).padStart(2, '0')}
          </span>
        )}
      </div>
      <p className="mt-2 font-medium text-amber-950 dark:text-amber-50">{question.text}</p>
      {question.whyAsking && (
        <p className="mt-1 text-amber-900 dark:text-amber-100">
          <span className="font-medium">{zh ? '原因' : 'Why'}: </span>
          {question.whyAsking}
        </p>
      )}
      {question.impactIfWrong && (
        <p className="mt-1 text-amber-900 dark:text-amber-100">
          <span className="font-medium">{zh ? '影响' : 'Impact'}: </span>
          {question.impactIfWrong}
        </p>
      )}
      {recommendedOption && (
        <p className="mt-1 text-amber-900 dark:text-amber-100">
          <span className="font-medium">{zh ? '建议' : 'Recommended'}: </span>
          {recommendedOption.label}
        </p>
      )}
      {escalation.followupQuestion && (
        <p className="mt-1 text-amber-900 dark:text-amber-100">
          <span className="font-medium">{zh ? '需要澄清' : 'Clarify'}: </span>
          {escalation.followupQuestion}
        </p>
      )}
    </div>
  )
}
