// New-session creation form. Split out of Sidebar.tsx; JSX copied verbatim.
import { useState } from 'react'
import { Clock } from 'lucide-react'
import { ROUND_WAIT_OPTIONS } from '../../constants/roundWait'
import { DEFAULT_SESSION_NAME, DEFAULT_SESSION_INSTRUCTION } from '../../constants/sessionDefaults'
import { useTranslation } from '../../i18n/translations'

interface NewSessionFormProps {
  show: boolean
  sessionName: string
  setSessionName: (value: string) => void
  instruction: string
  setInstruction: (value: string) => void
  roundWaitSeconds: number
  setRoundWaitSeconds: (value: number) => void
  independentReviewerEnabled: boolean
  setIndependentReviewerEnabled: (value: boolean) => void
  onCancel: () => void
  onCreate: () => void
  t: ReturnType<typeof useTranslation>['t']
  language: string
}

// A field pre-filled with its default renders grey until the value moves off
// that default, and always dark while focused. One latch per defaulted field.
function useDefaultValueField(defaultValue: string) {
  const [isDefault, setIsDefault] = useState(true)
  const [isFocused, setIsFocused] = useState(false)
  return {
    greyed: isDefault && !isFocused,
    onFocus: () => setIsFocused(true),
    onBlur: () => setIsFocused(false),
    onChange: (value: string) => {
      if (value !== defaultValue) setIsDefault(false)
    },
  }
}

export function NewSessionForm({
  show,
  sessionName,
  setSessionName,
  instruction,
  setInstruction,
  roundWaitSeconds,
  setRoundWaitSeconds,
  independentReviewerEnabled,
  setIndependentReviewerEnabled,
  onCancel,
  onCreate,
  t,
  language,
}: NewSessionFormProps) {
  const nameField = useDefaultValueField(DEFAULT_SESSION_NAME)
  const instructionField = useDefaultValueField(DEFAULT_SESSION_INSTRUCTION)

  if (!show) return null

  return (
    <div className="px-3 pb-3">
      <div className="p-4 bg-surface-50 dark:bg-surface-950 rounded-xl space-y-3 border border-surface-200 dark:border-surface-700">
        <input
          type="text"
          value={sessionName}
          onFocus={nameField.onFocus}
          onBlur={nameField.onBlur}
          onChange={(e) => {
            const value = e.target.value
            setSessionName(value)
            nameField.onChange(value)
          }}
          placeholder={t('sessionNamePlaceholder')}
          className={`w-full px-3 py-2 text-sm border border-surface-200 dark:border-surface-700 rounded-lg bg-white dark:bg-surface-900 placeholder:text-surface-400 focus:ring-2 focus:ring-accent-500/20 focus:border-accent-500 ${nameField.greyed ? 'text-surface-400' : 'text-surface-800 dark:text-surface-100'}`}
        />
        <textarea
          value={instruction}
          onFocus={instructionField.onFocus}
          onBlur={instructionField.onBlur}
          onChange={(e) => {
            const value = e.target.value
            setInstruction(value)
            instructionField.onChange(value)
          }}
          placeholder={t('researchGoalPlaceholder')}
          rows={12}
          className={`w-full px-3 py-2 text-sm border border-surface-200 dark:border-surface-700 rounded-lg bg-white dark:bg-surface-900 placeholder:text-surface-400 focus:ring-2 focus:ring-accent-500/20 focus:border-accent-500 resize-y min-h-[200px] ${instructionField.greyed ? 'text-surface-400' : 'text-surface-800 dark:text-surface-100'}`}
        />

        {/* Round Wait Time Setting */}
        <div className="p-3 bg-surface-50 dark:bg-surface-950 rounded-lg border border-surface-200 dark:border-surface-700">
          <div className="flex items-center gap-2 mb-2">
            <Clock className="w-4 h-4 text-accent-600 dark:text-accent-400" />
            <label className="text-sm font-medium text-surface-700 dark:text-surface-200">
              {language === 'zh' ? '轮次等待时间' : 'Round Wait Time'}
            </label>
          </div>
          <select
            value={roundWaitSeconds}
            onChange={(e) => setRoundWaitSeconds(parseInt(e.target.value))}
            className="w-full text-sm font-mono text-surface-700 dark:text-surface-200 bg-white dark:bg-surface-900 px-3 py-1.5 rounded border border-surface-200 dark:border-surface-700 focus:ring-2 focus:ring-accent-500/20 focus:border-accent-500"
          >
            {ROUND_WAIT_OPTIONS.map(opt => (
              <option key={opt.value} value={opt.value}>
                {language === 'zh' ? opt.labelZh : opt.labelEn}
              </option>
            ))}
          </select>
          <p className="text-xs text-surface-500 dark:text-surface-400 mt-2 leading-relaxed">
            {language === 'zh'
              ? '💡 每轮分析后等待用户输入的时间，超时后自动继续'
              : '💡 Wait time for user input between rounds, auto-continues on timeout'}
          </p>
        </div>

        <label className="flex items-start gap-2 p-3 bg-surface-50 dark:bg-surface-950 rounded-lg border border-surface-200 dark:border-surface-700 cursor-pointer">
          <input
            type="checkbox"
            checked={independentReviewerEnabled}
            onChange={(e) => setIndependentReviewerEnabled(e.target.checked)}
            className="mt-0.5"
          />
          <span className="text-xs text-surface-600 dark:text-surface-300 leading-relaxed">
            {language === 'zh'
              ? '启用独立的 Supervisor 审查（前瞻生效；已有决定不会追溯重审）'
              : 'Enable independent Supervisor review (prospective only; settled decisions are never retroactively reviewed)'}
          </span>
        </label>

        <div className="flex gap-2">
          <button
            onClick={onCancel}
            className="flex-1 px-3 py-2 text-sm text-surface-500 dark:text-surface-400 hover:bg-surface-100 dark:hover:bg-surface-800 rounded-lg"
          >
            {t('cancel')}
          </button>
          <button
            onClick={onCreate}
            disabled={!instruction.trim()}
            className="flex-1 px-3 py-2 text-sm bg-accent-600 text-white rounded-lg hover:bg-accent-700 disabled:opacity-50 font-medium"
          >
            {t('create')}
          </button>
        </div>
      </div>
    </div>
  )
}
