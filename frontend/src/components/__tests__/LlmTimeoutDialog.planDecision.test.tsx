import { fireEvent, render, screen } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'

import LlmTimeoutDialog from '../LlmTimeoutDialog'
import type { LlmFailureInfo } from '../../stores/domain'

function props(
  failureKind: string,
  allowedActions: string[],
  language: 'en' | 'zh' = 'en',
) {
  const llmFailureInfo: LlmFailureInfo = {
    agent: 'pi',
    model: '',
    llmServer: '',
    error: 'Host could not resolve the revision lineage.',
    nodeName: 'user_review_gate',
    generation: 1,
    failureKind,
    questionToken: 'token',
    allowedActions,
  }
  return {
    open: true,
    llmFailureInfo,
    timeRemaining: 0,
    hasCountdown: false,
    language,
    onRetry: vi.fn(),
    onSkip: vi.fn(),
    onTerminate: vi.fn(),
    onModifyAgent: vi.fn(),
    onClose: vi.fn(),
  }
}

describe('LlmTimeoutDialog plan decisions', () => {
  it('offers retry, fresh approval and stop for lineage damage', () => {
    const handlers = props(
      'plan_lineage_unresolved', ['retry', 'skip', 'terminate'],
    )
    render(<LlmTimeoutDialog {...handlers} />)
    expect(screen.getByText('Plan revision lineage needs a decision')).toBeInTheDocument()
    fireEvent.click(screen.getByText('Re-plan from the last approved plan'))
    fireEvent.click(screen.getByText('Approve as a brand-new plan'))
    fireEvent.click(screen.getByText('Stop and write report'))
    expect(handlers.onRetry).toHaveBeenCalled()
    expect(handlers.onSkip).toHaveBeenCalled()
    expect(handlers.onTerminate).toHaveBeenCalled()
  })

  it('hides actions the server did not allow', () => {
    render(<LlmTimeoutDialog {...props('plan_lineage_unresolved', ['terminate'])} />)
    expect(screen.getByText('Stop and write report')).toBeInTheDocument()
    expect(screen.queryByText('Re-plan from the last approved plan')).toBeNull()
    expect(screen.queryByText('Approve as a brand-new plan')).toBeNull()
  })

  it('labels retry as keeping the revision when no re-plan is possible', () => {
    const handlers = props(
      'plan_lineage_unresolved', ['retry', 'skip', 'terminate'],
    )
    ;(handlers.llmFailureInfo as LlmFailureInfo).replanAvailable = false
    render(<LlmTimeoutDialog {...handlers} />)
    expect(screen.getByText('Keep this revision for review')).toBeInTheDocument()
    expect(screen.queryByText('Re-plan from the last approved plan')).toBeNull()
    fireEvent.click(screen.getByText('Keep this revision for review'))
    expect(handlers.onRetry).toHaveBeenCalled()
  })

  it('never offers fresh approval for a declaration failure', () => {
    render(<LlmTimeoutDialog {...props('plan_declaration_unresolved', ['retry', 'terminate'])} />)
    expect(screen.getByText('Plan cohort declaration still invalid')).toBeInTheDocument()
    expect(screen.getByText('Give the model one more correction')).toBeInTheDocument()
    expect(screen.queryByText('Approve as a brand-new plan')).toBeNull()
  })
})
