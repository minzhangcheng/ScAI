import { render, screen } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'

import { translations } from '../../i18n/translations'
import type { Language } from '../../i18n/translations'
import { ResultsView } from '../results/ResultsView'

function translate(language: Language) {
  return (key: string, params?: Record<string, string | number>) => {
    let text = (translations[language] as Record<string, string>)[key] ?? key
    for (const [name, value] of Object.entries(params ?? {})) {
      text = text.replace(`{${name}}`, String(value))
    }
    return text
  }
}

function roundResult(roundNumber: number, phase: 'innovation' | 'integration') {
  return {
    round: roundNumber,
    roundNumber,
    round_number: roundNumber,
    phase,
    roundStatus: 'completed',
    evidenceStatus: 'substantive',
    resultIdentityKey: `${phase}:${roundNumber}`,
    direction: '',
    pathologyFindings: [],
    bioinformaticsFindings: [],
    biochemistryFindings: [],
    literatureFindings: [],
  }
}

function renderResults(language: Language, roundResults: ReturnType<typeof roundResult>[]) {
  return render(<ResultsView controller={{
    currentSession: {
      id: `session-${language}`, name: 'Results', status: 'completed', currentRound: 3,
      createdAt: '2026-12-21T00:00:00Z', instruction: 'test', treatmentGroups: [],
      dataFiles: [], biochemistryIndicators: [], roundResults,
    },
    curatedCount: 0,
    downloadReport: vi.fn(),
    expandedRounds: new Set(),
    graphicAbstract: null,
    integratedReport: null,
    language,
    loading: false,
    orderedFigures: [],
    publicationFigures: [],
    publicationTables: [],
    t: translate(language),
    toggleRound: vi.fn(),
  } as never} />)
}

describe('ResultsView round counts', () => {
  it('counts only planned rounds and names the integration rounds separately in English', () => {
    renderResults('en', [
      roundResult(1, 'innovation'),
      roundResult(2, 'innovation'),
      roundResult(3, 'integration'),
    ])

    expect(screen.getByText('Completed 2 analysis rounds')).toBeInTheDocument()
    expect(screen.getByText('Includes 1 integration rounds')).toBeInTheDocument()
  })

  it('uses the matching Chinese integration wording', () => {
    renderResults('zh', [
      roundResult(1, 'innovation'),
      roundResult(2, 'innovation'),
      roundResult(3, 'integration'),
    ])

    expect(screen.getByText('共完成 2 轮分析')).toBeInTheDocument()
    expect(screen.getByText('含 1 次集成')).toBeInTheDocument()
  })

  it('omits the integration line when every round is a planned round', () => {
    renderResults('en', [
      roundResult(1, 'innovation'),
      roundResult(2, 'innovation'),
    ])

    expect(screen.getByText('Completed 2 analysis rounds')).toBeInTheDocument()
    expect(screen.queryByText(/Includes/)).not.toBeInTheDocument()
  })
})
