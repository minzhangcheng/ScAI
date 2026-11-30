import { BlockingReasons } from './escalation/BlockingReasons'
import { ExtendDeadlineButton } from './ExtendDeadlineButton'
import { useTranslation } from '../i18n/translations'
import { useAppStore } from '../stores/appStore'
import type { GateTimingSource } from '../stores/domain'

interface Props {
  timingSource?: GateTimingSource | null
  gate?: 'plan' | 'annotation' | 'round_acceptance' | 'direction' | 'integration'
  language?: 'en' | 'zh'
}

/**
 * D1: an offline-expired or unverifiable gate clock is now a manual decision.
 * State that where the pending gate is shown; an ordinary (including manual)
 * wait renders nothing and keeps its existing UI.
 */
export function GateTimingNotice({ timingSource, gate, language: languageProp }: Props) {
  const gateClock = useAppStore(state => {
    const protocol = state.currentSession?.gateProtocol
    return gate && protocol?.gate === gate ? protocol.timingSource : null
  })
  const reasons = useAppStore(state => {
    const protocol = state.currentSession?.gateProtocol
    if (gate === 'plan' && ['plan_review', 'plan_revision'].includes(protocol?.gate ?? '')) return protocol?.reasons
    return gate && protocol?.gate === gate ? protocol.reasons : undefined
  })
  const reason = timingSource ?? gateClock
  const storeLanguage = useAppStore(state => state.language)
  const { t } = useTranslation(languageProp ?? storeLanguage)
  if (reason !== 'offline_expired' && reason !== 'unverifiable') {
    return <>
      <BlockingReasons reasons={reasons} language={languageProp ?? storeLanguage} />
      {gate && <ExtendDeadlineButton gate={gate} language={languageProp ?? storeLanguage} />}
    </>
  }
  return (
    <div
      role="status"
      className="rounded-lg border border-amber-300 bg-amber-50 px-4 py-2 text-sm text-amber-900 dark:border-amber-700 dark:bg-amber-950/40 dark:text-amber-200"
    >
      <BlockingReasons reasons={reasons} language={languageProp ?? storeLanguage} />
      {reason === 'offline_expired'
        ? t('gateTimingOfflineExpired')
        : t('gateTimingUnverifiable')}
    </div>
  )
}
