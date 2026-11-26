# ScAI Developer Handover

This guide describes the current architecture and the boundaries that matter when
maintaining ScAI. Release history is in [CHANGELOG.md](CHANGELOG.md). For setup,
usage, and operations, see the [README](../README.md), [User Guide](user-guide.md),
and [Administrator Manual](admin-manual.md).

**Version**: 0.65.91 · **Last updated**: 2026-11-26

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
| `backend/agents/` | PI, Bioinformatics, Literature, and optional specialist agents. |
| `backend/services/` | Session storage, task ownership, uploads, reports, and artifact services. |
| `backend/models/` | Pydantic request and state schemas. |
| `backend/utils/` | LLM protocols, settings resolution, Jupyter execution, and runtime persistence. |
| `backend/state.py` | Active session, workflow, task, lock, and WebSocket registries. |
| `frontend/src/components/`, `frontend/src/pages/` | Application UI and configuration pages. |
| `frontend/src/hooks/api/`, `frontend/src/stores/` | REST/WebSocket integration and Zustand state. |
| `clients/python/` | Python client and batch API. |
| `backend/tests/`, `test-profiles.toml`, `scripts/scai-test` | Backend tests and the supported test runner. |

Several large modules expose compatibility facades over split implementation
packages. For example, `backend/workflow/core.py` composes the workflow mixins;
frontend API hooks and stores also retain stable entry modules. Change the
implementation owner while preserving public imports and existing patch points.

## Workflow and configuration

`SingleCellAnalysisWorkflow` starts at `restore_entry`, which selects the correct
continuation node. Ordinary runs proceed through initialization, data profiling,
PI planning, optional modality analyses, Bioinformatics execution, literature
research, PI synthesis, and user feedback. Conditional routes handle plan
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
it instead of reading global configuration directly. PI, Bioinformatics, and
Literature are core agents; unavailable core models require user intervention.
Pathology, Biochemistry, Painter, Supervisor, and Technique are optional. Most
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

### Native gate presentation protocol and run budget (2026-11-24)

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

## Scientific decisions and evidence

The PI agent owns scientific planning, method review, evidence interpretation,
and synthesis. Host code may measure design facts, identify missing provenance,
and attach observations for PI review. Those observations do not reject tools,
force supplementary work, change a scientific result's status, withhold
evidence, or block reports. Authentication, parseable schemas, execution and
cohort identity, persistence integrity, resource limits, and artifact linkage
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

The analysis environment is Python-only. There is no R runtime or R service;
method guidance records relevant limitations of the Python alternatives.
Prompts and defaults remain neutral to organism, tissue, disease, and research
direction.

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
the session.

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

The login page displays the demo account hint (`demo` / `scaidemo`) in both
Chinese and English.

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

For a release, synchronize the backend and Python client versions, README,
this guide, and both administrator manuals. Add release notes to
[CHANGELOG.md](CHANGELOG.md), retaining earlier entries. Record source checks,
image builds, and deployment as separate outcomes.
