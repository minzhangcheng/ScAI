import { useState } from 'react'

import { apiFetch } from '../../hooks/useApi'
import type { ResearchMandate, Session } from '../../stores/domain'
import { transformResearchMandate } from '../../utils/transformLoadResponse'

interface Props {
  session: Session
  language?: 'en' | 'zh'
  onClose: () => void
  onSaved: (mandate: ResearchMandate) => void
}

const GATES = [
  ['plan_review', 'Plan review'],
  ['annotation', 'Annotation'],
  ['direction', 'Direction'],
  ['round_acceptance', 'Round acceptance'],
  ['integration', 'Integration'],
]

// Legacy keeps its existing round-wait behaviour; the mandate only changes the
// timing of plan review/revision, where cohort, reserved and authority
// conditions still stop for an explicit answer.
const LEGACY_RELEVANT_GATES = new Set(['plan_review', 'plan_revision'])

export function MandateDialog({
  session, language = 'en', onClose, onSaved,
}: Props) {
  const current = session.researchMandate
  const zh = language === 'zh'
  const [objective, setObjective] = useState(current?.objective || session.instruction || '')
  const [constraints, setConstraints] = useState(current?.constraints || [])
  const [redLines, setRedLines] = useState(current?.redLines || [])
  const [reserved, setReserved] = useState(current?.reservedDecisions || [])
  const [autonomy, setAutonomy] = useState(current?.autonomy || 'legacy')
  const [timeout, setTimeoutSeconds] = useState(
    current?.softEscalationTimeoutSeconds ?? -1,
  )
  const [unattendedHardWait, setUnattendedHardWait] = useState(
    current?.unattendedHardWaitSeconds != null
      ? String(current.unattendedHardWaitSeconds) : '',
  )
  const [maxAdditionalCycles, setMaxAdditionalCycles] = useState(
    String(current?.budget?.maxAdditionalCycles ?? 3),
  )
  const [maxDirectionRounds, setMaxDirectionRounds] = useState(
    current?.budget?.maxDirectionRounds != null
      ? String(current.budget.maxDirectionRounds) : '',
  )
  const [maxWallClockMinutes, setMaxWallClockMinutes] = useState(
    current?.budget?.maxWallClockMinutes != null
      ? String(current.budget.maxWallClockMinutes) : '',
  )
  const [allowedSamples, setAllowedSamples] = useState(
    (current?.cohortAuthorization?.allowedExcludedSamples || []).join('\n'),
  )
  const [allowedGroups, setAllowedGroups] = useState(
    (current?.cohortAuthorization?.allowedExcludedGroups || []).join('\n'),
  )
  const [allowedRegroupings, setAllowedRegroupings] = useState(
    (current?.cohortAuthorization?.allowedRegroupings || []).join('\n'),
  )
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const wait = Number(unattendedHardWait)
  const validHardWait = unattendedHardWait.trim() === '' || (
    Number.isSafeInteger(wait) && wait >= 0 && wait <= 2147483647
  )

  const save = async () => {
    setBusy(true)
    setError(null)
    try {
      const response = await apiFetch<any>(
        `/session/${session.id}/mandate`,
        {
          method: 'POST',
          body: JSON.stringify({
            objective,
            constraints,
            red_lines: redLines,
            reserved_decisions: reserved,
            autonomy,
            soft_escalation_timeout_seconds: timeout,
            unattended_hard_wait_seconds: unattendedHardWait.trim() === ''
              ? null : Number(unattendedHardWait),
            budget: {
              max_additional_cycles: parseInt(maxAdditionalCycles, 10),
              max_direction_rounds: maxDirectionRounds.trim() === ''
                ? null : parseInt(maxDirectionRounds, 10),
              max_wall_clock_minutes: maxWallClockMinutes.trim() === ''
                ? null : parseInt(maxWallClockMinutes, 10),
            },
            cohort_authorization: {
              allowed_excluded_samples: allowedSamples.split('\n').map(v => v.trim()).filter(Boolean),
              allowed_excluded_groups: allowedGroups.split('\n').map(v => v.trim()).filter(Boolean),
              allowed_regroupings: allowedRegroupings.split('\n').map(v => v.trim()).filter(Boolean),
            },
          }),
        },
      )
      const raw = response?.data?.research_mandate
      if (raw) onSaved(transformResearchMandate(raw) as ResearchMandate)
      onClose()
    } catch (err) {
      setError(String(err))
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/40 p-4">
      <div className="max-h-[90vh] w-full max-w-2xl overflow-y-auto rounded-2xl bg-white p-5 shadow-xl dark:bg-surface-900">
        <div className="mb-3 flex items-center justify-between">
          <h2 className="text-lg font-semibold">
            {zh ? '研究委托' : 'Research mandate'}
            {current && <span className="ml-2 text-xs text-gray-500">v{current.version}</span>}
          </h2>
          <button className="text-sm text-gray-500" onClick={onClose}>×</button>
        </div>
        <label className="mb-1 block text-sm font-medium">{zh ? '目标' : 'Objective'}</label>
        <textarea
          className="mb-3 w-full rounded-lg border p-2 text-sm dark:bg-surface-800"
          rows={3}
          aria-label={zh ? '目标' : 'Objective'}
          value={objective}
          onChange={event => setObjective(event.target.value)}
        />
        <label className="mb-1 block text-sm font-medium">{zh ? '约束' : 'Constraints'}</label>
        {constraints.map((value, index) => (
          <div key={index} className="mb-1 flex gap-2">
            <input
              className="flex-1 rounded border p-1.5 text-sm dark:bg-surface-800"
              value={value}
              onChange={event => setConstraints(prev =>
                prev.map((item, i) => i === index ? event.target.value : item))}
            />
            <button onClick={() => setConstraints(prev => prev.filter((_, i) => i !== index))}>×</button>
          </div>
        ))}
        <button className="mb-3 text-xs text-accent-600" onClick={() => setConstraints(prev => [...prev, ''])}>
          + {zh ? '添加约束' : 'Add constraint'}
        </button>
        <label className="mb-1 block text-sm font-medium">{zh ? '红线' : 'Red lines'}</label>
        {redLines.map((line, index) => (
          <div key={index} className="mb-1 flex gap-2">
            <input
              className="w-28 rounded border p-1.5 text-sm dark:bg-surface-800"
              placeholder="id"
              value={line.id}
              onChange={event => setRedLines(prev =>
                prev.map((item, i) => i === index ? { ...item, id: event.target.value } : item))}
            />
            <input
              className="flex-1 rounded border p-1.5 text-sm dark:bg-surface-800"
              placeholder={zh ? '红线内容' : 'Red line text'}
              value={line.text}
              onChange={event => setRedLines(prev =>
                prev.map((item, i) => i === index ? { ...item, text: event.target.value } : item))}
            />
            <button onClick={() => setRedLines(prev => prev.filter((_, i) => i !== index))}>×</button>
          </div>
        ))}
        <button className="mb-3 text-xs text-accent-600" onClick={() => setRedLines(prev => [...prev, { id: `r${prev.length + 1}`, text: '' }])}>
          + {zh ? '添加红线' : 'Add red line'}
        </button>
        <label className="mb-1 block text-sm font-medium">{zh ? '保留决定' : 'Reserved decisions'}</label>
        <div className="mb-3 grid grid-cols-2 gap-1">
          {GATES.map(([gate, label]) => (
            <label key={gate} className="flex items-center gap-2 text-sm">
              <input
                type="checkbox"
                checked={reserved.includes(gate)}
                onChange={event => setReserved(prev => event.target.checked
                  ? [...prev, gate]
                  : prev.filter(item => item !== gate))}
              />
              {label}
              {autonomy === 'legacy' && !LEGACY_RELEVANT_GATES.has(gate) && (
                <span className="text-[10px] text-slate-400">
                  {zh ? '（legacy 下不生效）' : '(ineffective in legacy)'}
                </span>
              )}
            </label>
          ))}
        </div>
        <label className="mb-1 block text-sm font-medium">{zh ? '自主模式' : 'Autonomy'}</label>
        <select
          className="mb-3 w-full rounded border p-2 text-sm dark:bg-surface-800"
          value={autonomy}
          onChange={event => setAutonomy(event.target.value as any)}
        >
          <option value="legacy">
            {zh ? 'Legacy（沿用现有等待时长）' : 'Legacy (existing timing)'}
          </option>
          <option value="manual">Manual (always ask the PI)</option>
          <option value="tiered">Tiered (co-PI decides within the mandate)</option>
        </select>
        {autonomy === 'legacy' && (
          <p className="mb-3 rounded bg-slate-50 p-2 text-xs text-slate-600 dark:bg-surface-800 dark:text-slate-300">
            {zh
              ? 'Legacy 沿用现有的轮次等待时长，除计划评审/修订外不使用本授权。计划门的队列变更、保留决定和授权条件仍会停下来等待你明确答复。'
              : 'Legacy keeps the existing round wait. It does not use this mandate for gates other than plan review/revision: plan-gate cohort changes, reserved decisions and authority conditions still stop for your explicit answer.'}
          </p>
        )}
        <label className="mb-1 block text-sm font-medium">
          {zh ? '允许排除的样本（每行一个）' : 'Allowed excluded samples (one per line)'}
        </label>
        <textarea
          className="mb-2 w-full rounded border p-2 text-sm dark:bg-surface-800"
          rows={2}
          aria-label={zh ? '允许排除的样本' : 'Allowed excluded samples'}
          value={allowedSamples}
          onChange={event => setAllowedSamples(event.target.value)}
        />
        <label className="mb-1 block text-sm font-medium">
          {zh ? '允许排除的分组（每行一个）' : 'Allowed excluded groups (one per line)'}
        </label>
        <textarea
          className="mb-2 w-full rounded border p-2 text-sm dark:bg-surface-800"
          rows={2}
          aria-label={zh ? '允许排除的分组' : 'Allowed excluded groups'}
          value={allowedGroups}
          onChange={event => setAllowedGroups(event.target.value)}
        />
        <label className="mb-1 block text-sm font-medium">
          {zh ? '允许的重新分组（精确描述，每行一个）' : 'Allowed regroupings (exact descriptions, one per line)'}
        </label>
        <textarea
          className="mb-2 w-full rounded border p-2 text-sm dark:bg-surface-800"
          rows={2}
          aria-label={zh ? '允许的重新分组' : 'Allowed regroupings'}
          value={allowedRegroupings}
          onChange={event => setAllowedRegroupings(event.target.value)}
        />
        <label className="mb-1 block text-sm font-medium">
          {zh ? '判断类升级超时（秒）' : 'Judgement escalation timeout (seconds)'}
        </label>
        <input
          type="number"
          className="mb-1 w-full rounded border p-2 text-sm dark:bg-surface-800"
          value={timeout}
          min={-1}
          onChange={event => setTimeoutSeconds(Number(event.target.value))}
        />
        <p className="mb-3 text-xs text-slate-500">
          {zh
            ? 'legacy：-1 继承常规轮等待（0 立即，正数倒计时，-1 无限）；tiered：-1 无限等待；manual 不自动计时。'
            : 'Legacy: -1 inherits the round wait (0 immediate, positive countdown, -1 indefinite); tiered: -1 waits indefinitely; manual never auto-times.'}
        </p>
        <label className="mb-1 block text-sm font-medium">
          {zh ? '无人值守硬等待上限（秒，非负整数）' : 'Unattended hard-wait limit (seconds, 0 or more)'}
        </label>
        <input
          type="number"
          className="mb-1 w-full rounded border p-2 text-sm dark:bg-surface-800"
          value={unattendedHardWait}
          min={0}
          step={1}
          placeholder={zh ? '留空关闭' : 'Blank disables'}
          aria-label={zh ? '无人值守硬等待上限' : 'Unattended hard-wait limit'}
          onChange={event => setUnattendedHardWait(event.target.value)}
        />
        <p className="mb-3 text-xs text-slate-500">
          {zh
            ? '留空关闭自动处置。0 表示问题发布后即可按策略处理。涉及授权的决定始终由你答复。'
            : 'Leave blank to disable. Zero allows eligible actions immediately after publication. Authorization always requires your answer.'}
        </p>
        <div className="grid grid-cols-3 gap-2">
          <label className="text-xs">
            {zh ? '额外周期' : 'Extra cycles'}
            <input
              type="number"
              min={0}
              className="mt-1 w-full rounded border p-2 text-sm dark:bg-surface-800"
              value={maxAdditionalCycles}
              onChange={event => setMaxAdditionalCycles(event.target.value)}
            />
          </label>
          <label className="text-xs">
            {zh ? '方向轮次上限' : 'Direction-round limit'}
            <input
              type="number"
              min={1}
              placeholder={zh ? '不限' : 'Unlimited'}
              className="mt-1 w-full rounded border p-2 text-sm dark:bg-surface-800"
              value={maxDirectionRounds}
              onChange={event => setMaxDirectionRounds(event.target.value)}
            />
          </label>
          <label className="text-xs">
            {zh ? '有效执行时限（分钟，不含等待用户）' : 'Active execution limit (min, excluding user waits)'}
            <input
              type="number"
              min={1}
              placeholder={zh ? '不限' : 'Unlimited'}
              className="mt-1 w-full rounded border p-2 text-sm dark:bg-surface-800"
              value={maxWallClockMinutes}
              onChange={event => setMaxWallClockMinutes(event.target.value)}
            />
          </label>
        </div>
        <p className="mb-3 text-xs text-gray-500">
          {zh ? '修改将在下一个决策点生效。' : 'Changes apply at the next gate.'}
        </p>
        {error && <div className="mb-2 text-sm text-red-600">{error}</div>}
        <div className="flex justify-end gap-2">
          <button className="rounded px-3 py-1.5 text-sm" onClick={onClose}>
            {zh ? '取消' : 'Cancel'}
          </button>
          <button
            className="rounded bg-accent-600 px-3 py-1.5 text-sm text-white disabled:opacity-50"
            onClick={() => void save()}
            disabled={busy || !objective.trim() || !validHardWait}
          >
            {busy ? 'Saving…' : (zh ? '保存' : 'Save')}
          </button>
        </div>
      </div>
    </div>
  )
}
