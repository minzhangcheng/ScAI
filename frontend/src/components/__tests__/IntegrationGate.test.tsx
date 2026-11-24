import { act, render, screen, fireEvent, waitFor } from '@testing-library/react'

import { describe, it, expect, vi } from 'vitest'
import { IntegrationGatePanel } from '../IntegrationGatePanel'

const candidates = [
  { direction: 'New direction A', direction_id: 'int_001' },
  { direction: 'New direction B', direction_id: 'int_002' },
]

describe('IntegrationGatePanel', () => {

  it('does not answer a no-wait gate on its own but lets the user let PI decide', async () => {
    const onLetPiDecide = vi.fn().mockResolvedValue(undefined)
    render(<IntegrationGatePanel cycle={1} candidates={candidates}
      onSubmit={async () => {}} onFinalize={async () => {}} onLetPiDecide={onLetPiDecide}
      onClose={() => {}} countdownSeconds={0} language="en" />)

    // A zero wait is resolved by the server gate timer (delegated_by=timer);
    // the browser must not submit the user decision by itself.
    await act(async () => {})
    expect(onLetPiDecide).not.toHaveBeenCalled()
    const button = screen.getByRole('button', { name: /let co-PI decide/i })
    expect(button).not.toBeDisabled()

    fireEvent.click(button)
    await waitFor(() => {
      expect(onLetPiDecide).toHaveBeenCalledTimes(1)
    })
  })

  it('moves focus into the dialog and traps Tab in both directions', async () => {
    render(<IntegrationGatePanel cycle={1} candidates={candidates}
      onSubmit={async () => {}} onFinalize={async () => {}} onLetPiDecide={async () => {}}
      onClose={() => {}} countdownSeconds={-1} language="en" open />)

    const dialog = screen.getByRole('dialog', { name: /Integration Analysis/i })
    const close = screen.getByRole('button', { name: /close/i })
    const continueButton = screen.getByRole('button', { name: /continue with selected/i })
    await waitFor(() => expect(close).toHaveFocus())

    continueButton.focus()
    fireEvent.keyDown(dialog, { key: 'Tab' })
    expect(close).toHaveFocus()

    fireEvent.keyDown(dialog, { key: 'Tab', shiftKey: true })
    expect(continueButton).toHaveFocus()
  })

  it('traps focus among enabled controls while an action is submitting', async () => {
    const pending = new Promise<void>(() => {})
    render(<IntegrationGatePanel cycle={1} candidates={candidates}
      onSubmit={() => pending} onFinalize={async () => {}} onLetPiDecide={async () => {}}
      onClose={() => {}} countdownSeconds={-1} language="en" open />)

    const dialog = screen.getByRole('dialog', { name: /Integration Analysis/i })
    const close = screen.getByRole('button', { name: /close/i })
    const checkboxes = screen.getAllByRole('checkbox')
    fireEvent.click(checkboxes[0])
    fireEvent.click(screen.getByRole('button', { name: /continue with selected/i }))
    await waitFor(() => expect(screen.getByRole('button', { name: /continue with selected/i })).toBeDisabled())

    checkboxes[1].focus()
    fireEvent.keyDown(dialog, { key: 'Tab' })
    expect(close).toHaveFocus()

    fireEvent.keyDown(dialog, { key: 'Tab', shiftKey: true })
    expect(checkboxes[1]).toHaveFocus()
  })
})
