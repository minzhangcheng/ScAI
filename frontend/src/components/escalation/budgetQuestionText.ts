import type { EscalationRequest } from '../../stores/domain'

const hostText: Record<string, string> = {
  'The run budget prevents admitting this next direction round. Choose how to proceed.': '当前运行预算不足以开始下一轮研究方向分析。请选择下一步。',
  'An extension grants one exact kind of budget; accepting or stopping reports stored work without starting a new round.': '追加预算仅适用于所选类别。接受预算限制或停止时，将使用已有结果生成报告。',
  'Extend direction rounds by one': '增加一轮研究方向分析',
  'Extend wall-clock time by 30 minutes': '增加 30 分钟运行时间',
  'Accept the budget limit and report stored work': '接受预算限制，用已有工作生成报告',
  'Stop and report stored results': '停止并用已有结果生成报告',
  'Extend by one execution cycle and start the revision': '增加一次执行机会并开始修订',
  'Extend direction rounds by one and start the revision': '增加一轮研究方向分析并开始修订',
  'Extend wall-clock time by 30 minutes and start the revision': '增加 30 分钟运行时间并开始修订',
  'An extension is durable for its exact kind; accepting records the unfinished work as a limitation.': '追加的额度只适用于所选预算类别。接受现状时，未完成的工作将记为限制。',
  'Accept with limitations and close': '接受剩余限制并结束审查',
  'No uncharged dispatch is allowed. The requested change cannot run without a durable extension of the exhausted kind.': '执行修订需要追加已经耗尽的那一类预算。',
}

export function budgetQuestionText(row: EscalationRequest, text: string, language: 'en' | 'zh'): string {
  if (language !== 'zh' || !(row.subcontext === 'run_budget' || (row.context === 'batch_review'
    && (row.hardTrigger?.includes('budget') || row.question.options.some(option =>
      Object.keys(option.action).some(key => key.startsWith('extension_'))))))) return text
  if (hostText[text]) return hostText[text]
  const batch = /^The execution budget for scope (.+) is exhausted, but the co-PI still requires a changed plan\.$/.exec(text)
  if (batch) return `范围 ${batch[1]} 的执行预算已用尽，协作研究员仍需修订计划。`
  if (row.subcontext === 'run_budget') {
    const kinds: Record<string, string> = { direction_rounds: '研究方向轮数', wall_clock: '运行时间' }
    return text.replace(/(direction_rounds|wall_clock) exhausted \(used=([^,]+), limit=([^)]+)\)/g,
      (_, kind: string, used: string, limit: string) => `${kinds[kind]}已用尽（已用 ${used}，上限 ${limit}）`)
  }
  return text
}
