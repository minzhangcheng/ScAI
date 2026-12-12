import { describe, expect, it } from 'vitest'

import { reportAppendixResources } from './ReportStatus'

describe('reportAppendixResources', () => {
  it('allows staged plan files in the report preview', () => {
    const resources = reportAppendixResources({ related_reports: {
      round_reports: [{ filename: 'history/rounds/round_1_1.html' }],
      plan_files: [{ filename: 'plans/r01-stage1.md' }, { filename: 'plans/analysis-record.md' }],
    } })
    expect(resources).toEqual(expect.arrayContaining([
      'history/rounds/round_1_1.html', 'plans/r01-stage1.md', 'plans/analysis-record.md']))
  })
})
