import type { BlockingReason } from '../../stores/domain'

const labels = {
  authority: ['Authorization required', '需要授权'],
  reserved: ['Decision reserved for the PI', '研究负责人保留决定'],
  recovery: ['Uncertain recovery', '恢复状态不确定'],
  unknown: ['Unknown trigger', '未知触发原因'],
  evidence: ['Evidence requires review', '证据需要核查'],
} as const

function reasonLabel(reason: BlockingReason, zh: boolean) {
  const code = reason.code
  if (!reason.requiresHuman) return null
  const kind = code.includes('authority') ? 'authority'
    : code === 'reserved_decision' ? 'reserved'
    : /recovery|recovered|unverifiable|offline_expired/.test(code) ? 'recovery'
    : /^(annotation_|core_claim_|conclusion_readiness_|design_change)/.test(code) ? 'evidence'
    : 'unknown'
  return labels[kind][zh ? 1 : 0]
}

export function BlockingReasons({ reasons, language }: {
  reasons?: BlockingReason[], language: 'en' | 'zh'
}) {
  if (!reasons?.length) return null
  return <ul aria-label={language === 'zh' ? '等待原因' : 'Reasons for waiting'} className="list-disc pl-5 text-sm">
    {reasons.map(reason => {
      const label = reasonLabel(reason, language === 'zh')
      return <li key={reason.code + ':' + reason.detail}>
        {label && <strong>{label} · </strong>}{reason.detail || reason.code}
      </li>
    })}
  </ul>
}
