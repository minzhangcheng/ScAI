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

/** Whether the document belongs to a side run rather than the workflow.
 *
 * Chat delegations and user-requested supplementary analyses keep their own
 * plans. They never become the session's workflow plan, but the plan panel
 * shows them while they run.
 */
export function isSidePlan(doc: Pick<PlanDocView, 'stage'>): boolean {
  return doc.stage === 'chat' || doc.stage === 'supp'
}

/** Resolve the plan document that belongs to the session's current position.
 *
 * A running side plan (Chat, supplementary analysis) is shown first, so the
 * panel follows the work that is actually executing. Side plans count only
 * while they are approved or executing; once one finishes the panel returns
 * to the workflow plan. `activePlanKey` never points at a side plan.
 *
 * The backend names the workflow plan in `activePlanKey`. Sessions restored
 * from older releases fall back to the last document that is still part of
 * the plan book.
 */
export function activePlanDoc(
  session: Pick<Session, 'planDocs' | 'activePlanKey'> | null | undefined,
): PlanDocView | null {
  const docs = session?.planDocs ?? []
  if (docs.length === 0) return null
  for (let i = docs.length - 1; i >= 0; i -= 1) {
    const doc = docs[i]
    if (isSidePlan(doc) && (doc.status === 'approved' || doc.status === 'executing')) return doc
  }
  const key = session?.activePlanKey
  if (key) {
    const match = docs.find((doc) => doc.key === key)
    if (match && !isSidePlan(match)) return match
  }
  for (let i = docs.length - 1; i >= 0; i -= 1) {
    if (docs[i].status !== 'superseded' && !isSidePlan(docs[i])) return docs[i]
  }
  return null
}
