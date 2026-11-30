import type { EscalationRequest } from '../../stores/domain'
import { budgetQuestionText } from './budgetQuestionText'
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

const GATE_ZH: Record<string, string> = {
  plan_review: '计划审查', plan_revision: '计划修订', annotation: '细胞注释', direction: '研究方向',
  run_budget: '运行预算', round_acceptance: '本轮审查', integration: '跨方向整合', batch_review: '批次审查', mid_batch: '批次中途请示',
}

export function EscalationBanner({ escalation, language = 'en', countdown }: Props) {
  const zh = language === 'zh'
  const kind = escalation.subcontext === 'run_budget' ? 'run_budget' : escalation.gate || escalation.context || ''
  const categoryZh = { hard: '必须人工处理', authority: '需要授权', judgement: '协作研究员请示' }
  const localize = (text: string) => budgetQuestionText(escalation, text, language)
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
          {zh ? (GATE_ZH[kind] || kind) : gateLabel(kind)} · {zh ? categoryZh[escalation.category] : CATEGORY_LABEL[escalation.category]}
        </span>
        {escalation.hardTrigger && (
          <span className="text-xs text-amber-800 dark:text-amber-200">
            {zh && escalation.hardTrigger === 'run_budget_exhausted' ? '运行预算已用尽' : escalation.hardTrigger.replace(/_/g, ' ')}
          </span>
        )}
        {countdown != null && countdown >= 0 && escalation.deadlineAt && (
          <span className="ml-auto font-mono text-xs text-amber-900 dark:text-amber-100">
            {Math.floor(countdown / 60)}:{String(countdown % 60).padStart(2, '0')}
          </span>
        )}
      </div>
      <p className="mt-2 font-medium text-amber-950 dark:text-amber-50">{localize(question.text)}</p>
      {question.whyAsking && (
        <p className="mt-1 text-amber-900 dark:text-amber-100">
          <span className="font-medium">{zh ? '原因' : 'Why'}: </span>
          {localize(question.whyAsking)}
        </p>
      )}
      {question.impactIfWrong && (
        <p className="mt-1 text-amber-900 dark:text-amber-100">
          <span className="font-medium">{zh ? '影响' : 'Impact'}: </span>
          {localize(question.impactIfWrong)}
        </p>
      )}
      {recommendedOption && (
        <p className="mt-1 text-amber-900 dark:text-amber-100">
          <span className="font-medium">{zh ? '建议' : 'Recommended'}: </span>
          {localize(recommendedOption.label)}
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
