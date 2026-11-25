import { act, renderHook } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import { useAppStore, type Session } from '../../../stores/appStore'
import { useAnalysisPanelLifecycleActions } from './useAnalysisPanelLifecycleActions'

const currentSession: Session = {
  id: 'session-upload',
  name: 'Upload idempotency',
  status: 'waiting_input',
  currentRound: 1,
  createdAt: '2026-09-01T00:00:00Z',
  instruction: '',
  treatmentGroups: [],
  dataFiles: [],
  biochemistryIndicators: [],
  roundResults: [],
}

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  })
}

function options(overrides: Record<string, unknown> = {}) {
  return {
    currentSession,
    language: 'en',
    isForwardResumeBlocked: () => false,
    addMessage: vi.fn(),
    resumeAnalysis: vi.fn().mockResolvedValue(undefined),
    continueRound: vi.fn().mockResolvedValue(undefined),
    pauseAnalysis: vi.fn().mockResolvedValue(undefined),
    stopAnalysis: vi.fn().mockResolvedValue(undefined),
    wsConnected: true,
    wsConnect: vi.fn(),
    setShowFeedbackDialog: vi.fn(),
    setStopping: vi.fn(),
    setShowStopDialog: vi.fn(),
    ...overrides,
  }
}

interface Recorded {
  uploads: Array<{
    url: string
    clientUploadId: string
    filename: string
    /** ``/upload/data`` declares the section; ``/upload/file`` has none. */
    section: string
    dataType: string
  }>
  answers: Array<{ uploaded_files: Array<Record<string, unknown>> }>
}

/**
 * Route every fetch by URL.  `uploadReply` decides the answer for one upload
 * call so a test can fail a single attachment.
 */
function mockServer(
  uploadReply: (filename: string, call: number) => Response,
  { answerStatus = 200 }: { answerStatus?: number } = {},
): Recorded {
  const recorded: Recorded = { uploads: [], answers: [] }
  let uploadCalls = 0
  vi.stubGlobal('fetch', vi.fn((input: string | URL | Request, init?: RequestInit) => {
    const url = String(input)
    if (url.includes('/upload/')) {
      const form = init?.body as FormData
      const file = form.get('file') as File
      recorded.uploads.push({
        url,
        clientUploadId: String(form.get('client_upload_id') ?? ''),
        filename: file?.name ?? '',
        section: form.get('section') == null ? '' : String(form.get('section')),
        dataType: form.get('data_type') == null ? '' : String(form.get('data_type')),
      })
      uploadCalls += 1
      return Promise.resolve(uploadReply(file?.name ?? '', uploadCalls))
    }
    recorded.answers.push(JSON.parse(String(init?.body ?? '{}')))
    if (answerStatus >= 400) {
      return Promise.resolve(jsonResponse({ detail: 'answer rejected' }, answerStatus))
    }
    return Promise.resolve(jsonResponse({
      ok: true,
      data: { continuation_started: true },
    }))
  }))
  return recorded
}

describe('attachment upload identity', () => {
  beforeEach(() => {
    vi.restoreAllMocks()
    vi.spyOn(console, 'error').mockImplementation(() => undefined)
    useAppStore.setState({ currentSession })
  })

  it('does not re-upload a published attachment when only the text changed', async () => {
    const recorded = mockServer(
      () => jsonResponse({ data: { file_id: 'file-one', filename: 'counts.csv' } }),
      { answerStatus: 500 },
    )
    const lifecycle = options()
    const { result } = renderHook(() => useAnalysisPanelLifecycleActions(lifecycle))
    const file = new File(['payload'], 'counts.csv', { type: 'text/csv' })
    const draft = [{ file, targetAgent: 'bioinformatics' as const }]

    await act(async () => {
      await result.current.handleDialogSend('first wording', draft)
    })
    await act(async () => {
      await result.current.handleDialogSend('second, edited wording', draft)
    })

    expect(recorded.uploads).toHaveLength(1)
    expect(recorded.answers).toHaveLength(2)
    expect(recorded.answers[0].uploaded_files).toEqual([
      { type: 'file', filename: 'counts.csv', id: 'file-one' },
    ])
    expect(recorded.answers[1].uploaded_files).toEqual(
      recorded.answers[0].uploaded_files,
    )
  })

  it('retries only the failed attachment under the same client upload id', async () => {
    const recorded = mockServer(
      (filename, call) => (filename === 'broken.csv' && call === 2)
        ? jsonResponse({ detail: 'server exploded' }, 500)
        : jsonResponse({ data: { file_id: `id-${filename}`, filename } }),
      { answerStatus: 200 },
    )
    const lifecycle = options()
    const { result } = renderHook(() => useAnalysisPanelLifecycleActions(lifecycle))
    const good = new File(['good'], 'good.csv', { type: 'text/csv' })
    const bad = new File(['bad'], 'broken.csv', { type: 'text/csv' })
    const draft = [
      { file: good, targetAgent: 'bioinformatics' as const },
      { file: bad, targetAgent: 'bioinformatics' as const },
    ]

    await act(async () => {
      await result.current.handleDialogSend('send both', draft)
    })
    expect(recorded.answers).toHaveLength(0)
    expect(lifecycle.addMessage).toHaveBeenCalledWith(expect.objectContaining({
      type: 'error',
      content: expect.stringContaining('broken.csv: server exploded'),
    }))
    const brokenId = recorded.uploads.find(u => u.filename === 'broken.csv')?.clientUploadId
    expect(brokenId).toBeTruthy()

    await act(async () => {
      await result.current.handleDialogSend('send both again', draft)
    })

    // Only the failed file is uploaded again, under its original id.
    expect(recorded.uploads).toHaveLength(3)
    expect(recorded.uploads[2]).toMatchObject({
      filename: 'broken.csv',
      clientUploadId: brokenId,
    })
    expect(recorded.answers).toHaveLength(1)
    expect(recorded.answers[0].uploaded_files).toEqual([
      { type: 'file', filename: 'good.csv', id: 'id-good.csv' },
      { type: 'file', filename: 'broken.csv', id: 'id-broken.csv' },
    ])
  })

  it('sends the data id for inputs and the stored name for generic files', async () => {
    // §7.3.1: the two endpoints define two different references.  A data file
    // (analysis input) is referenced by the DataFile id the answer applies; a
    // generic attachment never carries an id and uses the stored file name.
    const recorded = mockServer(
      (filename) => filename === 'notes.txt'
        ? jsonResponse({ data: { filename: 'notes-stored.txt' } })
        : jsonResponse({ data: { file_id: 'data-file-id', filename: 'slide.png' } }),
    )
    const lifecycle = options()
    const { result } = renderHook(() => useAnalysisPanelLifecycleActions(lifecycle))
    const slide = new File(['img'], 'slide.png', { type: 'image/png' })
    const notes = new File(['notes'], 'notes.txt', { type: 'text/plain' })

    await act(async () => {
      await result.current.handleDialogSend('describe', [
        { file: slide, targetAgent: 'pathology' as const },
        { file: notes, targetAgent: 'pi' as const },
      ])
    })

    expect(recorded.uploads.map(u => u.url)).toEqual([
      '/api/session/session-upload/upload/data',
      '/api/session/session-upload/upload/file',
    ])
    // The data endpoint declares the section it belongs to; the generic one
    // has no section at all.
    expect(recorded.uploads[0].section).toBe('pathology')
    expect(recorded.uploads[1].section).toBe('')
    expect(recorded.answers[0].uploaded_files).toStrictEqual([
      { type: 'image', filename: 'slide.png', id: 'data-file-id' },
      { type: 'file', filename: 'notes-stored.txt' },
    ])
  })

  it('drops the reference of a file removed from the draft', async () => {
    const recorded = mockServer(
      (filename) => jsonResponse({ data: { file_id: `id-${filename}`, filename } }),
    )
    const lifecycle = options()
    const { result } = renderHook(() => useAnalysisPanelLifecycleActions(lifecycle))
    const kept = new File(['keep'], 'kept.csv', { type: 'text/csv' })
    const dropped = new File(['drop'], 'dropped.csv', { type: 'text/csv' })

    await act(async () => {
      await result.current.handleDialogSend('both', [
        { file: kept, targetAgent: 'bioinformatics' as const },
        { file: dropped, targetAgent: 'bioinformatics' as const },
      ])
    })
    await act(async () => {
      await result.current.handleDialogSend('kept only', [
        { file: kept, targetAgent: 'bioinformatics' as const },
      ])
    })

    expect(recorded.answers[1].uploaded_files).toEqual([
      { type: 'file', filename: 'kept.csv', id: 'id-kept.csv' },
    ])
    // Re-adding the removed file later is a new attachment, not a stale ref.
    await act(async () => {
      await result.current.handleDialogSend('both again', [
        { file: kept, targetAgent: 'bioinformatics' as const },
        { file: dropped, targetAgent: 'bioinformatics' as const },
      ])
    })
    const droppedUploads = recorded.uploads.filter(u => u.filename === 'dropped.csv')
    expect(droppedUploads).toHaveLength(2)
    expect(droppedUploads[1].clientUploadId).not.toBe(droppedUploads[0].clientUploadId)
    expect(recorded.answers[2].uploaded_files).toHaveLength(2)
  })
})
