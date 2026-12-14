# ScAI Developer Handover

This guide describes the current architecture and the boundaries that matter when
maintaining ScAI. Release history is in [CHANGELOG.md](CHANGELOG.md). For setup,
usage, and operations, see the [README](../README.md), [User Guide](user-guide.md),
and [Administrator Manual](admin-manual.md).

**Version**: 0.68.19 · **Last updated**: 2026-12-14

## Architecture and source map

ScAI combines a React/Vite frontend, a FastAPI backend, LangGraph orchestration,
and a local Jupyter kernel for each analysis session. REST handles configuration,
uploads, and lifecycle operations; WebSockets stream progress and results.
Long-running workflows execute as background asyncio tasks. Session artifacts
are stored on disk, while SQLite holds users, encrypted credentials, and global
application metadata.

| Location | Responsibility |
| --- | --- |
| `backend/main.py`, `backend/routes/` | Application lifecycle, HTTP routes, and WebSockets. |
| `backend/constants.py` | Version, graph-node registry, workflow signals, and node mappings. |
| `backend/workflow/` | Planning, execution, review, synthesis, and report orchestration. |
| `backend/agents/` | Co-PI (PI agent), Bioinformatics, Literature, and optional specialist agents. |
| `backend/services/` | Session storage, task ownership, uploads, reports, and artifact services. |
| `backend/services/research_mandate.py`, `backend/services/escalations.py`, `backend/services/gate_decisions.py` | Mandate policy, hard-trigger evaluation, structured escalation lifecycle, and durable gate decisions. |
| `backend/services/run_budget.py`, `backend/services/execution_cycles.py`, `backend/services/independent_review.py`, `backend/services/batch_dossier.py` | Active-time and cycle budgets, Supervisor review, and bounded batch review packets. |
| `backend/services/claim_ledger.py`, `backend/services/working_memory/`, `backend/services/cohort_identity.py` | Claim/evidence provenance, bounded agent memory, and cohort identity. |
| `backend/models/` | Pydantic request and state schemas. |
| `backend/utils/` | LLM protocols, settings resolution, Jupyter execution, and runtime persistence. |
| `backend/state.py` | Active session, workflow, task, lock, and WebSocket registries. |
| `frontend/src/components/`, `frontend/src/pages/` | Application UI and configuration pages. |
| `frontend/src/hooks/api/`, `frontend/src/stores/` | REST/WebSocket integration and Zustand state. |
| `clients/python/` | Python client and batch API. |
| `backend/tests/`, `backend/tests/test-profiles.toml`, `scripts/scai-test` | Backend tests and the supported test runner. |

Several large modules expose compatibility facades over split implementation
packages. For example, `backend/workflow/core.py` composes the workflow mixins;
frontend API hooks and stores also retain stable entry modules. Change the
implementation owner while preserving public imports and existing patch points.

## Workflow and configuration

`SingleCellAnalysisWorkflow` starts at `restore_entry`, which selects the correct
continuation node. Ordinary runs proceed through initialization, data profiling,
Co-PI planning, optional modality analyses, Bioinformatics execution, literature
research, Co-PI synthesis, and user feedback. Text plans execute in bounded
batches, each reviewed before the next can start. `run_budget_gate` parks the
run when a budget cannot admit more work, and `mid_batch_park` holds a batch
whose executor has asked the PI a question. Conditional routes handle plan
revision, further rounds, integration, and reporting. Stage 1 covers initial
exploration and annotation; Stage 2 performs the approved downstream analyses.
The final report sequence is summary, graphic abstract, then detailed report.

`WORKFLOW_GRAPH_NODES` in `backend/constants.py` is authoritative and is checked
against `backend/workflow/graph.py`. Adding or renaming a node also requires
updating its agent/result mappings, restore targets, serialized state consumers,
and relevant graph and restore tests. A restored user decision continues after
its parked gate; replaying the gate would duplicate the action.

Agent configuration resolves through `AgentSettingsProvider` in three layers:

1. Global defaults in `backend/config/_config.py`.
2. Per-user credentials and settings through `backend/utils/config_resolver.py`.
3. Session overrides on `AnalysisState`.

The provider reads the current session settings on each access. Agent code uses
it instead of reading global configuration directly. The Co-PI (PI agent),
Bioinformatics, and Literature are core agents; unavailable core models require
user intervention. Pathology, Biochemistry, Painter, Supervisor, and Technique
are optional. Most
agents inherit `BaseAgent`; `SupervisorAgent` exposes a parallel interface.
LLM protocol handling and English output enforcement live in
`backend/utils/llm_client.py`.

The Python client supports session submission, completion monitoring, and export
downloads; see its [README](../clients/python/README.md). Routine decision gates
use `analysis.round_wait_seconds` (default 300). Exceptional LLM failures use a
separate recovery policy: the first two dialogs retry automatically and the
third waits for an explicit action. Annotation-tool failures require an explicit
Retry, Skip, or Terminate choice. These recovery paths do not change the routine
wait setting.

## Research mandate, autonomy, and decision records

`ResearchMandate` (`backend/models/schema_parts/mandate.py`) holds the objective,
constraints, red lines, reserved decisions, autonomy mode, soft escalation
timeout, run budget, and cohort authorization. `POST
/api/session/{session_id}/mandate` validates and versions it. A gate captures a
mandate snapshot when its question is published, so an edit takes effect at the
next gate. The mandate gates are `MANDATE_GATES` in
`backend/services/research_mandate.py`; reserving `plan_review` also reserves
`plan_revision`.

- `legacy` (default): existing round-wait behavior. The mandate applies only to
  plan review and revision, where cohort changes, reserved decisions, and
  authority conditions still require an explicit answer.
- `manual`: every gate asks the user; no timer is armed.
- `tiered`: the co-PI decides judgement gates within the mandate. A judgement
  question may apply its recommendation after `soft_escalation_timeout_seconds`
  (`-1` waits indefinitely; in legacy, `-1` inherits the round wait).

A question is `hard`, `authority`, or `judgement`. `evaluate_predecision_triggers`
selects one hard trigger in the order `reserved_decision`, `annotation_risk`,
`sample_count_conflict`, `conclusion_not_ready`, `core_claim_contradiction`; a
non-legacy gate without its captured policy becomes `missing_mandate_policy`.
Citing `[red_line:<id>]` or `[objective:<id>]` in `why_asking` makes a question
`authority`. Hard and authority questions have no timer and no delegation
option; an unknown citation id also disables delegation and drops the
recommendation.

`EscalationRequest` (`backend/models/schema_parts/escalations.py`) carries at
most four options, a status (`queued`, `open`, `answered`, `withdrawn`,
`timed_out`), and a resolution phase (`received`, `applied`, `consumed`). Free
text is interpreted by the co-PI into one action, with at most one
clarification. Each applied answer becomes a `GateDecisionRecord` with its actor
(`user`, `co_pi`, or `timer`), mandate version, and optional `snapshot_id`; the
UI decision log is built from these records and batch-review history. Restoring
a record's snapshot creates a new session.

Independent Supervisor review (`backend/services/independent_review.py`, toggled
through `POST /api/session/{session_id}/independent-reviewer`) checks co-PI
decisions on annotation, stage-1 close, direction, and core claims. Only an
`agree` outcome lets the co-PI decision apply; any other outcome, including
`unavailable` when no Supervisor model is configured, escalates to the user.
The review policy digest includes the enabled flag, so a boundary captured while
review was off is never reviewed retroactively. A recovered pending attempt
becomes `uncertain` instead of being replayed.

## Innovation plan scope and foundation evidence

Round 1 exploration establishes the accepted foundation: an approved plan, its
successful execution receipts, and, when available, the Stage 1 AnnData
checkpoint. `backend/services/plan_scope.py` captures that identity once as an
`AcceptedFoundationInventory` and renders it as neutral context for later
Innovation rounds and Stage 2 planning.

Before an Innovation plan is approved, `validate_plan_scope_for_approval`
returns one typed decision: executable (`valid`), repairable
(`scope_correctable`), missing Host evidence (`evidence_missing`), or invalid
(`invalid`). The Host repairs technical identity fields (scope contract version
and inventory id) at most once per lineage/round/stage/logical task; this
one-shot correction is separate from the executor revision budget. Missing
foundation evidence normally parks the run at `wait_for_user_input` with the
missing items and available Host sources instead of asking a planner to invent
provenance. When single-cell evidence is otherwise complete but no usable
Round 1 AnnData checkpoint exists, the Host publishes one explicit decision
instead: recapture from the live kernel, continue from execution receipts with
a durable report disclosure, or stop and write the report. The answer is
accepted only with that presentation's question token and is persisted with
the inventory before planning or reporting continues. The decision and its
audit record are persisted before any notification or further model request.

## Native gate presentation and supplementary work (2026-11-24)

Native decision gates (plan review/revision, annotation, direction, integration,
round acceptance) now publish a server-owned presentation identity through
`backend/services/gate_decisions.py`. Answers must carry `origin`
(`user` or `client_countdown`), the current `gate_instance_id`, and the
`presentation_revision`; missing or stale identity is rejected with HTTP 409
before any mutation. Timer origins are accepted only for the action the timer
owns and only at or after the persisted `deadline_at` (2-second skew tolerance);
approval and modification always require a real user origin. The presentation
also persists `deadline_at`, so a closed browser no longer grants the old
60-second grace. Pausing a session freezes the remaining time in the same forced
save and resuming re-arms it only after the save succeeds; gate waits consult
the Pause transition before treating an expiry as authoritative.

A Pause in progress blocks timer consumption until the Pause explicitly rolls back or a later Resume is durable. A lock timeout returns `pause_not_acquired` and execution continues. A durable Pause with an unavailable runtime checkpoint returns `paused_runtime_not_persisted` and leaves the session paused. A failed session-state write returns `session_state_save_failed` and rolls the transition back.

Pause takes locks in this order when they are needed: receipt, batch tail, executor turn, session, lifecycle. No session lock is held while a workflow yields its tail or executor turn. The landing marker and request-time gate clock stay in workflow memory until the final session commit freezes the clocks, stops the budget and saves the paused state. A declined write restores the fields from just before that commit. Cancellation before submitting a write leaves no receipt. Once submitted, the caller observes the actual writer result. After a successful write, it updates the cache and sends any required wake before propagating cancellation.

| Resume caller | Durable authorization | Result |
| --- | --- | --- |
| User explicitly resumes a paused analysis | Current session and, where applicable, suspended intent | Rearm the clocks and resume the named work. An unresolved question remains open. |
| Client requests recovery of an accepted answer or supplement | Matching presentation, revision and receipt or request | Start its consumer once. An intervening user Pause takes priority and returns 409. |
| Reconnect or headless startup | Saved restart intent or already runnable state | Hold a user-paused session. A technical PAUSED state authorizes only the target recorded in the intent. |

A waiting input or annotation status takes priority over inferring a report from round counts, including when the final-round presentation has yet to be published. Legacy holds the question on reconnect. Manual and tiered restore the workflow node that owns the question. Immediate Stop withdraws the current cold authorization. Stop and summarize authorizes only the summary. At a species question it records an explicit skip for that prompt.

For ordinary, cold and partial reports, Stop and publication take the same lock. If publication wins, the report remains completed. If Stop wins, the report stays cancelled across reconnects. Explicit Resume authorizes a fresh report generation on the retained analysis. Explicit Run starts analysis work.

Clients posting to `/api/session/{session_id}/report/partial/approve` can send `{"client_request_id":"<one id per click>"}`. Reuse the ID when retrying a request. A completed ID returns its original generation. A cancelled ID returns HTTP 409, including after a later approval. A new click can approve another generation when the current one has finished or stopped. Another click during an active generation returns 409. Clients that omit the ID can replay the current approval and receive 409 after cancellation.

For a pre-intent cold plan approval, explicit Resume first reuses an existing dispatch or budget question uniquely tied to the old dispatch id. A provable approval with no handoff receives a dispatch intent. Ambiguous evidence quarantines the old dispatch and reopens the plan for explicit confirmation under a new identity. A cold report has one generation id. A replacement owner can take over its running record when the original worker has gone. The published report metadata carries the cold decision ID, lineage and lifecycle generation. A reconnect can match those fields to the current report even if the process stopped after publishing its files and before recording completion in the session.

Round Continue submits an empty, identity-bound answer to `/human-input`. Species Skip is an explicit species-dialog action. An explicit Resume routes a frozen species question to its saved planning or validation node, including on the last round. After validation has been settled, the matching tool checkpoint can reconstruct the result without asking the question again. Supplement admission retires its presentation and keeps the request id and lineage for the consumer. Server-side data references join pending inputs only when the round answer is applied. Generic attachments use the returned stored filename. A retry with `client_upload_id` reconciles the durable publishing record and checks endpoint, metadata and digest before replaying a receipt.

A stale answer without a request id receives 409 once the next presentation is current. Clients that supply a stable request id can replay the original receipt for the same identity and content. Conflicting content requires a new user decision. On a newer session version, the UI drops older lifecycle responses.

For live plan answers, cold plan edits and native round input, a successful receipt means the answer is recoverable from disk. The gate remains waiting with `answer_state=answer_received`. A cold receipt can return `resume_required=true` so the client can start its consumer. While the receipt is pending, prepare reuses it, timers cannot decide the gate and a different answer receives HTTP 409. Withdrawal must be persisted before a new revision is actionable. Application of the original answer, its decision record and any dispatch intent share the workflow's save. A synchronously approved cold plan commits those effects before reconnect. A lost-response retry with the same identity and content can replay the saved result.

A supplementary HTTP 409 points the client at the current question. Preserve the draft and require another user click on that question, including a new acknowledgement when required. Changes in this remediation belong to the existing development line.

Cold sessions get their identity from the idempotent
`POST /api/session/{session_id}/gate-presentation/prepare` route. `/load` and
WebSocket reconnect remain read-only, and structured read-only sessions are
never written. A live publish records the same prepared key as the cold prepare
route. A verifiable deadline still in the future retains its original
`deadline_at`. A deadline that elapsed offline or lacks verifiable timing
evidence requires an explicit human decision. Plan gates additionally carry
their plan id and may be hard waits (`wait_seconds=-1`) for reserved, cohort,
authority, or other hard triggers; `hard_wait_confirmed` is required to approve
through one. The same identity and confirmation also apply to answers on the
four escalation-backed gates, which send `origin`, `gate_instance_id`,
question/presentation revisions, and `hard_wait_confirmed`; countdown answers
are recorded with `actor="timer"`, and a cold annotation answer may receive one
409 `presentation_republished` after the server republishes its identity, which
the client resolves by refreshing the presentation. Plan gates answered through
the generic escalation route carry the identical contract: their decision is
recorded under the actual plan slot (`plan_review` or `plan_revision`) with the
acting actor. A pending answer keeps its presentation while it awaits application. Applying
the answer retires the presentation and its hard-wait flags; a cold prepare
restores the durable protocol-ready bit, and Resume pushes the re-armed gate
clock. Cross-owner queue promotions share the promoting transaction and publish
readiness only after the save.

Supplementary analysis is recorded as immutable `SupplementaryCharge` rows on
`RoundLoopState` (`backend/services/supplementary_budget.py`). Automatic co-PI
or timer supplements consume the shared additional-execution-cycle budget
(`backend/services/execution_cycles.py`); direct user requests are exempt from
cycles but still blocked by the wall clock. A request whose provenance cannot be
determined is refused rather than executed without a charge, and an
already-admitted charge rechecks the wall clock when it starts. Recovery keeps
the recorded budget scope and charge identity when they are present. Legacy
`-1` batch-review timers inherit the round wait captured when the review
started; tiered `-1` stays indefinite. When the shared budget refuses an
automatic (co-PI or annotation-triggered) supplement, the decision is rolled
back and a hard question is published on the original gate instead of failing
the session.

## Plan review gates and the plan envelope (2026-12-02)

A plan is presented through two gate names: `plan_review` for a planning-
dialogue presentation and `plan_revision` for an execution-review-initiated
revision (a pending `pending_execution_review` whose review asked for changes)
or an explicit revision gate. Both are accepted by
`backend/services/gate_actions.py` and by the cold/live plan receipt path, and
`backend/services/escalations.py` builds the same approve/skip options for
either name. Publishing a `plan_revision` gate without those options raised
`ValueError: no actionable options for plan_revision`, which failed the workflow
and left the durable status at `running` with an open decision nobody could see
or answer; `stop` with `summarize` then stranded in `generating_report`, because
report generation needs a live workflow.

The plan envelope's checklist is advisory: `PlanDeliverable.text` is never
parsed by the Host and the list is bounded so the review stays readable. Both
bounds — at most 20 items and 500 characters per text item — are stated to the
planning model in the generation, revision, and PI-finalizer prompts. A
structural checklist error (item count, duplicate id, invalid kind, empty
text) gets one correction round whose message names the concrete violation
(e.g. "deliverables 有 23 项，上限 20；第 3 项 text 有 812 字符"). If it
persists, `PlanGenerationFailure` reaches the existing LLM-failure
intervention instead of dropping commitments. Only over-long text is clamped,
and only after that correction round, by
`normalize_plan_deliverables(..., clamp_text=True)`
(`backend/models/schema_parts/session.py`); user checklist edits stay strict.
Persisted plans load with the clamp because 0.68.6 rejected and 0.68.7
truncated over-limit checklists.

New plans carry a `lineage_contract` marker and never point `revision_of` at
an uncommitted draft: generation walks the previous plan's own chain to its last
committed ancestor (`lineage_parent_for`,
`backend/services/plan_versions.py`) and leaves the pointer empty when there is
none. Approval resolves the predecessor before writing anything
(`resolve_revision_predecessor`, `backend/services/plan_approval.py`): a
committed `revision_of` first, then the dialogue history, then a pending
`request_changes` review whose plan and stage match the current round. Only
pre-0.68.7 data with no committed ancestor may be approved once as first
planning. Any other unresolved lineage raises `PlanHostIntegrityError`: the
approval rolls back, the user's answer stays pending, the gate is not terminal,
and the web intervention offers re-plan (once), approve as a brand-new plan
(only without a pending execution review), or stop with the report. A re-plan
keeps the planning dialogue running from the committed predecessor instead of
ending the dialogue and presenting that already-executed plan to the gate
again. The next round still revises the draft the gate rejected, so the
correction feedback reaches the content the user already reviewed, while the
executed plan stays the lineage and approval base; direct approval only
rewrites a declared predecessor that resolves to that same committed plan, and
any other declaration reaches the Host as lineage damage instead of being
re-based silently. The one-shot PI finalizer has no dialogue loop left: its
"retry" keeps the finalized revision as the gate subject without spending the
dialogue's re-plan budget, and the intervention payload's `replan_available:false`
makes the button read "keep this revision". "Approve as a brand-new plan" is
applied directly as a user approval (`pending_actor="user"` with
`lineage_override="fresh"`) rather than by re-entering the gate, so in tiered
mode a Co-PI or timer approval cannot run again without the override; it reads
the pending receipt under the receipt lock, consumes a `modify` receipt the PI
interpreted as "proceed", and still asks the cohort-declaration question when
that budget is spent. A refused save during that fresh approval is treated like
any other durable answer: the approval rolls back, the plan and the pending
receipt are unchanged, and the session parks at `waiting_plan_review` (not as a
running task) so Resume can re-apply the same answer, exactly as the gate does
for a durable receipt; the parked status is pushed to the open page as a
projection-only sync (`persist=False`). The parked answer is required and
identity-checked: withdrawing or replacing it during or just before the park
returns the wrapper to the gate, which interprets a new answer itself, instead
of approving without a receipt, consuming a replacement as the original, or
dropping into another planning round. The V1 `blocking` payload for a plan-lineage question carries
`replan_available`, so non-web callers can tell re-plan from "keep this
revision". The offered actions keep the stable `retry`, `skip`,
`terminate` order. Repeated
invalid cohort declarations are counted per stable scope key; after two
corrections the same dialog offers one more model correction (up to two grants)
or a stop. The chosen action is recorded on the gate-decision audit row (a
successful fresh approval with `lineage_override="fresh"`; a re-plan or stop with
`applied=false`). REST callers see two distinct 409 families: a cold plan
approval that hits Host-integrity damage returns 409 with the failure `code` and
`return_to_gate=true` (nothing was written, the gate stays open), while the
intervention endpoint returns 409 `stale_gate_question` or `action_not_allowed`
when the question token or the offered action set does not match.

`SCAI_PLAN_GATE_TRACE=1` (off by default) logs why a plan-gate receipt is or is
not applied — missing receipt, closed presentation context, plan or scope
mismatch, authority refusal, and each step of the approval write
(`backend/workflow/planning_parts/review.py`). Tracing is tolerant: a malformed
receipt or a failed lazy field is logged at debug level and never changes the
gate's decision. The accepted/rejected receipt
path is otherwise invisible, and a silently dropped answer only shows up as a
gate that republishes itself.

## Batch execution, review, and run budgets

Each text-plan batch is a dispatch counted by `backend/services/execution_cycles.py`.
After a batch is persisted, `_run_text_plan_batch_review`
(`backend/workflow/agent_nodes/text_plan_batch.py`) runs the mandatory co-PI
review over a bounded dossier from `backend/services/batch_dossier.py`. The
review records `close_review` (continuing with `continue_workflow`,
`stage2_planning`, or `end_analysis`), `request_changes`, `inspect`,
`consult_literature`, `escalate`, or `review_failed`. A question to the user uses
context `batch_review`, key `batch:{dispatch_id}:{review_id}`, and the mandate
and round wait frozen at the review boundary. A timer may apply only a
recommended judgement action, never cohort consent (`accept_design`), a cycle
extension, or `request_changes` without a stated change. A mid-batch park
(`backend/workflow/agent_nodes/mid_batch.py`) accepts only `continue` with
guidance, `stop`, or `request_plan_revision`.

Result collection goes through `_collect_text_bioinformatics_results`
(`backend/workflow/agent_nodes/bioinformatics_node.py`), which carries the
executor's `agent_suggestions` into `final_result` for the batch dossier and the
independent review. A method reference that survived a refactor without its
definition failed every first batch with `AttributeError` after its retries;
`_collect_agent_suggestions` is a module-level helper again, bounded the way its
consumers are (20 entries, 600 characters). It reads the `report_findings`
analysis-log step (dict or `AnalysisStep`) and its `findings_suggestions`
field; the executor result has no top-level suggestion keys.

`_check_review_owner` ends a review only for a recorded stop intent, read
through the derived `round_loop.summary_requested` property (a user request or
a Co-PI/timer origin). `round_loop.phase` is a stored field whose default is
`stopped` and is not advanced to `executing` by the first approval, so treating
that value as a user stop terminated the run
right after result collection and skipped synthesis and the final report.

Execution-driven plan revisions are bounded separately from scientific review.
`consume_execution_revision_attempt` in `backend/workflow/helpers.py` charges
one shared credit per lineage/round/stage/logical task only when the batch did
not finish cleanly; a `request_changes` after a clean batch is ordinary review
and stays unbounded. The ceiling is
`MAX_EXECUTION_REVISION_ATTEMPTS = 2`. Attempt identity is persisted before the
executor request and the ledger is idempotent per attempt, so a replay cannot
spend a credit twice. When the credit is exhausted the batch closes with its
recorded limitations instead of re-planning the same failure.

`backend/services/run_budget.py` enforces direction-round and active wall-clock
limits. The clock stores active intervals only: Pause, gate waits, and batch
reviews park it by key, and `reconcile_usage_on_load` never charges offline time
after a restart. Extensions are per lineage and bound to a policy digest that
includes the base limit, so changing the base does not inherit an older
extension. When a limit blocks admission, `run_budget_gate`
(`backend/services/run_budget_gate.py`) publishes, after a durable save, at most
four options: one more direction round, 30 more active minutes, accept the
limit and report stored work, or stop. Cycle exhaustion is handled in the batch
review, which offers a one-cycle extension.

## Scientific decisions and evidence

The PI agent owns scientific planning, method review, evidence interpretation,
and synthesis. It is labelled **Co-PI** in the user interface; the human user is
the PI and retains final authority. Host code may measure design facts, identify
missing provenance, and attach observations for PI review. Those observations do
not reject tools, force supplementary work, change a scientific result's status,
withhold evidence, or block reports. Authentication, parseable schemas, execution
and cohort identity, persistence integrity, resource limits, and artifact linkage
remain technical contracts enforced by the host.

Method guidance is stored in `backend/data/method_rules.yaml` and retrieved
through `backend/services/method_rules.py`. Its enforcement values are
`advisory` and `guidance`. Compatibility APIs in
`backend/services/statistical_gates.py` always expose `blocking == []`, all
findings as advisories, and `passed is True`. Scientific acceptance belongs to
the PI, including when provenance is incomplete or methods are debatable.

Bioinformatics tools register plans, scores, methods, sample counts, findings,
tables, and figures alongside their execution identities. Preserve that linkage
through persistence and report assembly. A completed execution proves that code
ran; scientific sufficiency requires separate review. Retain older registered
plans and scores so the PI can assess the full record.

The claim/evidence ledger (`backend/services/claim_ledger.py`) stores bounded
claims, evidence links, and relations. Claim status (`candidate`, `supported`,
`refuted`, `inconclusive`, `withdrawn`) is an attributed assessment by the
co-PI, a reviewer, or the user. The host validates identity, source resolution,
lineage visibility, and execution freshness (`source_valid`) but never derives
scientific status from that check. `backend/services/ledger_triggers.py` feeds
core-claim contradictions to the hard-trigger evaluation.

Current-round findings are bound to successful execution receipts by
`backend/services/finding_evidence.py`. `evidence_verified` is the
all-or-nothing technical verdict; `evidence_linked_count` and
`evidence_total_count` keep the denominator so one unbound finding does not hide
the linked remainder, and `RoundResult` carries the same counts into reports.
Presenting a finding catalog to a model is capped independently of that
denominator.

Bioinformatics working memory (`backend/services/working_memory/`) is
host-assembled and token-bounded: prior findings, lineage, design maps, kernel
state, and handoff records, plus explicit recall and probe tools. It is not a
transcript replay.

The analysis environment is Python-only. There is no R runtime or R service;
method guidance records relevant limitations of the Python alternatives.
Prompts and defaults remain neutral to organism, tissue, disease, and research
direction.

The pre-planning profiling pass (`backend/agents/bioinformatics/profiling.py`)
is the only place replicate counts are measured. It returns `completed` only
when `register_sample_counts` produced usable records; a model that ends its
turn without registering gets one reminder, an exhausted step budget gets one
extra turn, and a still-empty pass returns `incomplete`. The profiling node
records `sandbox_state["profiling_status"]` and warns/notifies on anything other
than `completed`; `_plan_shared_context` then tells the planner that replicate
counts are unverified so the declared design is only a fallback.

The Data tab lists uploaded files and manually entered biochemistry indicators.
Image-extracted values and legacy indicators remain available to analysis but
are excluded from the input table and counts. Preserve indicator origin and
provenance notes through session reload and configuration export/import.

## Session storage and recovery

The in-process `sessions` mapping holds active state. Durable session records
include `session.json`, workspace files, uploads, notebook and checkpoint data,
runtime state, reports, and logs. `backend/services/session_store.py` manages
disk writes and eviction; per-session locks serialize mutations. A UI status or
live kernel alone does not establish that a workflow or report is complete.

Ordinary saves persist supported top-level kernel values to
`<session>/states/<id>_session.pkl`. A signed runtime manifest records the
revision, saved and skipped names, and serializer version. Integrity signatures
are stored under the installation's integrity directory.
`_commit_pkl_transaction` in `backend/utils/sandbox_parts/regular_save.py`
commits the dump, signatures, metadata, and manifest together using a
crash-recoverable journal. Recovery completes or rolls back an interrupted
transaction before the next load.

The same transaction pairs a generation with notebook metadata, a SQLite backup
of the LangGraph checkpoint, and the Bioinformatics step checkpoint when present.
These copies live under `<session>/states/generation/<revision>/`. When live
state has advanced beyond a committed runtime dump, continuation can restore
this pair and disclose the rollback through `runtime_persistence.pair_restore`.
Retirement remains the fallback when no usable pair exists. `session.json`, the
notebook itself, and workspace files have separate write paths; the paired
checkpoint carries the corresponding analysis state.

A failed save keeps the previous committed generation and reports the failure
without parking the analysis on a new gate. Unsupported values are named in
`skipped_names`; a failed write does not publish a partial dump.
`backend/services/legacy_state_sanitizer.py` clears obsolete control fields on
load and import. It refuses an unfinished legacy restore transaction, including
an unreadable journal, because the session files may describe different points
in the run. Such a transaction must be completed or rolled back before running
the session. Sessions saved with a legacy structured plan load read-only
(`backend/services/plan_format.py`): results, reports, exports, and snapshots
remain available, but no new analysis can run.

Decision snapshots are an **experimental, opt-in** facility under
`backend/services/round_snapshots/`, enabled by an absolute `SCAI_SNAPSHOT_DIR`.
They copy an ordinarily committed generation before annotation confirmation,
direction decisions, and round acceptance; they do not add another serialization
mechanism. Capture is automatic, and restoration creates a new session with an
appropriate workflow continuation. Reports and logs are not copied. Automatic
pruning is disabled unless `SCAI_SNAPSHOT_FREE_SPACE_RESERVE_GB` is configured.
Keep independent backups; decision snapshots are not backups.

For notebook reproducibility, see [Notebook Replay](notebook-replay.md). That
procedure compares a recorded run with a fresh kernel in the same installation;
it is separate from production runtime recovery.

## Kernel runtime boundary

On Linux, the trusted launcher in `backend/utils/kernel_startup/launcher.py`
installs Landlock before importing workspace code. Startup requires Landlock
ABI 3 or newer. Native writes are limited to three per-session roots: the
workspace, the dill state directory, and the private kernel temporary directory.
The surrounding session directory remains host-owned. The roots must exist and
must not be symlinks or resolve to `/`.

The trusted startup code also installs a CPython audit hook that blocks ordinary
local process creation. Use threads or a remote scheduler. Local Dask clusters
use threaded workers; PyTorch `DataLoader` requires `num_workers=0`.
`DASK_DATAFRAME__QUERY_PLANNING=false` retains the dataframe behavior required by
arboreto. The shared `/dev/shm` is not kernel-writable.

The expression-scale contract (`backend/utils/expression_contract_parts/`)
follows the matrix a call actually uses: an explicit `layer` or `use_raw` is
resolved at runtime, and a dynamic selection is deferred instead of guessed
during preflight. `rank_genes_groups` keeps its "`raw` when present" default,
while `score_genes` gives a declared layer precedence and rejects only an
explicit `use_raw=True`.

This boundary does not restrict reads or network access. Non-Linux enforcement
is best effort, native FFI can bypass Python audit events, and the runtime state
directory remains kernel-writable. It is not a complete host or confidential-data
sandbox.

## Figures and reports

PI vision review judges scientific accuracy and presentation. Supervisor review
is advisory and cannot turn a successfully rendered figure into an execution
failure. The renderer in `backend/services/figure_layout.py` separately measures
layout inside the live kernel before saving. Objective blocking collisions can
exclude a figure from publication and gallery eligibility. An absent or invalid
measurement is unverified; consumers use the measured severity and shared
eligibility helpers instead of inferring acceptance from a filename or review
label.

Publication identity follows registered artifacts, logical figure IDs, and
revision lineage. Keep reports and galleries linked to the materialized output
of the recorded execution. Files remaining on disk do not automatically make
an earlier revision eligible for publication.

New analyses save PI-authored round chapters for reuse in final reports, with
global methods and synthesis sections. Captions and artifact references remain
bound to their saved versions; later limitations are disclosed separately.
The live detailed-report path is `backend/agents/supervisor_agent.py`; the
fallback is `backend/services/report/generator.py`. Keep both aligned with the
shared report services. Scientific caveats are disclosed to readers and the PI;
host validation checks structure, artifact references, and renderability.

Graphic-abstract images are validated at every exit by
`validate_image_payload` in `backend/utils/llm_client_parts/media.py`: line
breaks and an optional `data:` prefix are stripped, base64 is decoded strictly,
and the bytes must carry a PNG/JPEG/GIF/WebP signature (SVG and text are not
images). The Painter, the review-unavailable candidate set, the report HTML
(sniffed MIME, escaped attributes, omission disclosure), the JPEG writer, the
session/report serializer and `GET /graphic-abstract` all use that check; an
invalid persisted payload is omitted with `image_invalid=true`, never embedded.

## Accounts and access

Users can change their username after current-password verification;
administrators can rename non-deleting accounts. User IDs remain stable, so
sessions, API keys, and per-user configuration survive a rename. Preserve
username uniqueness, account-status checks, and write-time authorization in
`backend/routes/auth.py`, `backend/routes/admin.py`, and `backend/utils/db.py`.

Readonly accounts can download existing figure, table, report, and
reproducibility bundles through the explicit download routes. Downloads still
enforce session ownership and account status, stage archives in temporary
storage, and do not grant session-write access. Reproducibility bundles support
both the POST API form and GET links embedded in report HTML.

Session reads reject a missing credential with `401` before any ownership or
existence lookup, so an anonymous caller cannot use status or timing as a
session-existence oracle. Ownership is then checked against the durable session
record before a mutating loader runs.

The login page displays the demo account hint (`demo` / `scaidemo`) in both
Chinese and English.

Model-provider keys are never ScAI platform keys. Every save path
(`ConfigV1` default/agent/literature/Google entries, the agent-settings request
bodies and the user config route) rejects a value starting with `scai_` with
`这是 ScAI API key，请填写模型服务的 key`; `OpenAICompatibleClient` and
`GoogleDeepResearchClient` repeat the check at construction so a config saved
before this validation fails visibly instead of returning opaque 401s.

## Development and verification

Run `./start.sh --dev` for the development server. Deployment, environment
variables, volumes, backup, and administration are documented in the
[Administrator Manual](admin-manual.md) and [Chinese Administrator Manual](admin-manual-zh.md).

The supported Python test entry point is `scripts/scai-test`:

```bash
scripts/scai-test fast backend/tests/test_version_consistency.py
scripts/scai-test client
scripts/scai-test kernel
scripts/scai-test backend-full
scripts/scai-test -- <raw pytest args>
```

Choose the smallest profile that covers the changed behavior. The runner uses
the immutable, digest-verified dependency image, a read-only checkout, disabled
network access, and separate evidence storage. It does not fall back to host
pytest. The frontend entry point is
`scripts/scai-frontend-test --install-and-test`; its isolated npm installation
requires network access and is a separate operation. See
[Test Strategy](test-strategy.md) for the complete environment and evidence
contract.

Each supported run records source and image identity, collection, outcomes, and
artifact evidence under `test-results/`. A passing focused run covers only its
selected tests. Test evidence does not establish that an application image was
built or deployed, that an existing session was repaired, or that a scientific
conclusion is valid. Preserve executable bits and trusted startup file modes
when copying a checkout.

When changing routes, update registration and `backend/tests/route_snapshot.json`.
When changing workflow or serialized state, check restore paths and older
sessions as well as ordinary execution. Keep schemas at route boundaries and
business logic in services. Add regression coverage for the affected behavior,
run the relevant supported checks, and run `git diff --check`.

Gate answers reach the workflow through three distinct paths, and a REST-only
driver must know which one applies. A **running** workflow consumes REST answers
itself: the answer is saved durably and the live gate loop picks it up, with or
without a WebSocket. When the workflow object is **not loaded** (process restart,
idle unload) but the question was already published, the cold answer is saved and
starts a headless consumer that applies it
(`backend/tests/test_b3_host_answer_restart.py`). Only when a workflow failed
before it published the question — the pre-0.68.7 `plan_revision` crash is the
recorded case — is there nothing for REST to answer: the session shows no open
question, and the operator must Resume in the web UI (or reconnect the
`scai.jwt.v1` WebSocket and reopen the presentation). Holding a WebSocket is
convenient for observing republished questions but is not required for the first
two paths.

For a release, synchronize the backend and Python client versions, README,
this guide, and both administrator manuals. Add release notes to
[CHANGELOG.md](CHANGELOG.md), retaining earlier entries. Record source checks,
image builds, and deployment as separate outcomes.
