import { AlertTriangle } from 'lucide-react'

import { useTranslation, type Language } from '../../i18n/translations'

export interface HardWaitConfirmProps {
  language: Language
  confirmed: boolean
  onChange: (confirmed: boolean) => void
}

/**
 * Explicit confirmation control for hard/authority gates. The backend rejects
 * option answers on such rows unless hard_wait_confirmed is true, so the UI
 * must make the user acknowledge the displayed decision instead of answering
 * silently on their behalf.
 */
export function HardWaitConfirm({ language, confirmed, onChange }: HardWaitConfirmProps) {
  const { t } = useTranslation(language)
  return (
    <div className="mb-3 rounded-lg border border-amber-300 bg-amber-50 p-3 text-left dark:border-amber-700 dark:bg-amber-950/40">
      <div className="flex items-start gap-2">
        <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-600 dark:text-amber-400" />
        <div className="min-w-0">
          <p className="text-sm font-medium text-amber-900 dark:text-amber-200">{t('gateHardWaitTitle')}</p>
          <p className="mt-1 text-xs text-amber-800 dark:text-amber-300">{t('gateHardWaitBody')}</p>
          <label className="mt-2 flex cursor-pointer items-start gap-2 text-xs text-amber-900 dark:text-amber-200">
            <input
              type="checkbox"
              className="mt-0.5"
              checked={confirmed}
              onChange={event => onChange(event.target.checked)}
            />
            <span>{t('gateHardWaitConfirm')}</span>
          </label>
        </div>
      </div>
    </div>
  )
}
