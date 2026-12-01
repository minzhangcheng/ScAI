import type { RoundSummary } from '../../types'
import type { GateTimingSource } from '../../stores/domain'
import type { AnnotationData } from '../../utils/annotationGate'
import type { AnalysisPlan } from '../planReview/usePlanReviewController'
import type { ExplorationReport } from '../ExplorationReportDialog'

/** Whether the gate actions may be answered for the current presentation. */
export type GateActionReadiness =
  | 'ready'
  | 'preparing'
  | 'failed'
  /** The answer is durably received but no consumer has applied it yet. */
  | 'received'

export interface PlanReviewData {
  plan?: AnalysisPlan | null
  dialogue_html?: string
  phase?: string
  round?: number
  stage?: string
  wait_seconds?: number | null
  // Presentation identity / hard-wait fields carried by the plan_review
  // message itself, so the dialog is correct even when state_sync is late.
  gate_instance_id?: string | null
  presentation_revision?: number | null
  plan_id?: string | null
  deadline_at?: string | null
  timing_source?: GateTimingSource | null
  hard_wait?: boolean
  hard_wait_reason?: string | null
  requires_explicit_user?: boolean
  trigger_code?: string | null
  trigger_detail?: string | null
  sample_conflicts?: Array<Record<string, unknown>> | null
  lineage_id?: string | null
  state_version?: number | null
  content_loading?: boolean
}

export interface ExplorationReportData extends Partial<ExplorationReport> {
  report_a?: ExplorationReport
  round_summary?: { summary?: string }
  html_url?: string
  detailed_report_url?: string
}

export interface RoundSummaryContent {
  report_segment_id?: string | null
  round?: number
  max_rounds?: number
  summary?: string
  findings?: string[]
  data_requests?: { pathology?: string[]; biochemistry?: string[]; other?: string[] }
  status?: string
  pathology_findings?: string[]
  bioinformatics_findings?: string[]
  biochemistry_findings?: string[]
  literature_findings?: string[]
  literature_source_types?: string[]
  phase?: string
  integration_candidates?: {
    direction: string
    score?: number
    notes?: string
    [key: string]: unknown
  }[]
  integration_report_summary?: string
  lineage_id?: string
  direction?: string
  direction_key?: string
  result_identity_key?: string
}

export interface AnalysisPanelDialogState {
  annotationData: AnnotationData | null
  feedbackRoundData: RoundSummary | null
  explorationReportData: ExplorationReportData | null
  integrationGateData: any
  planReviewData: PlanReviewData | null
}

/** Body accepted by POST /session/{id}/escalations/{row_id}/answer.
 *  The identity fields are required by the backend for native gates; the
 *  browser always submits user decisions with origin='user'. */
export interface EscalationAnswerRequest {
  option_index?: number
  action?: Record<string, unknown>
  text?: string
  expected_question_revision?: number | null
  expected_gate_instance_id?: string | null
  origin?: 'user' | 'client_countdown'
  /** The backend ignores this extra field today; it is sent so the request
   *  carries the same presentation identity as native gate routes. */
  presentation_revision?: number | null
  hard_wait_confirmed?: boolean
}
