import type { PlanDocView, Session } from '../stores/appStore'

/** Insert or replace a plan document, preserving creation order. */
export function upsertPlanDoc(
  docs: PlanDocView[] | undefined,
  doc: PlanDocView,
): PlanDocView[] {
  const current = docs ?? []
  const index = current.findIndex((item) => item.key === doc.key)
  if (index === -1) return [...current, doc]
  const next = current.slice()
  next[index] = doc
  return next
}

/** Resolve the plan document that belongs to the session's current position.
 *
 * The backend names the running plan in `activePlanKey`. Sessions restored
 * from older releases fall back to the last document that is still part of
 * the plan book.
 */
export function activePlanDoc(
  session: Pick<Session, 'planDocs' | 'activePlanKey'> | null | undefined,
): PlanDocView | null {
  const docs = session?.planDocs ?? []
  if (docs.length === 0) return null
  const key = session?.activePlanKey
  if (key) {
    const match = docs.find((doc) => doc.key === key)
    if (match) return match
  }
  for (let i = docs.length - 1; i >= 0; i -= 1) {
    if (docs[i].status !== 'superseded') return docs[i]
  }
  return null
}
