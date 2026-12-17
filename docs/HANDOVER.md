# ScAI Developer Handover

This guide describes the current architecture and the boundaries that matter when
maintaining ScAI. Release history is in [CHANGELOG.md](CHANGELOG.md). For setup,
usage, and operations, see the [README](../README.md), [User Guide](user-guide.md),
and [Administrator Manual](admin-manual.md).

**Version**: 0.69.27 · **Last updated**: 2026-12-17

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
| `backend/tests/`, `backend/tests/test-profiles.toml`, `scripts/scai-test` | Backend tests and the supported test runner. |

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

Planning and execution use living Markdown checklist plans kept in
`backend/services/plan_book.py`. The PI drafts the plan as Markdown and reviews
it before the user gate; the user approves or edits the Markdown itself, and the
approved plan is stored on `AnalysisState.plan_docs` and rendered to
`<session>/plans/` (`<key>.md`, `index.md`, `analysis-record.md`). During an
ordinary Bioinformatics run the executor ticks executed steps through
`update_plan` and proposes pending-only revisions through `propose_plan_change`;
the host records each decision and lets the PI decide in-loop (accept, edit,
reject, or escalate to the user for review). Once `plan_max_revisions` changes
have been applied to the plan (accepted or edited, including user-approved
escalations), further change proposals are rejected, and an execution that
escalates past the limit stops for a person to review. The PI performs one
end-of-run check (bounded by `plan_end_check_max_continues`), and finding-evidence
links are attached mechanically when results are collected. Plan changes are
published to the frontend plan panel. Chat delegations that run Bioinformatics
create their own plan (`chat-NNN`, approved by the PI, not made active): the
executor ticks it through the run's explicit plan key, cannot propose changes,
PI corrections remove the pending steps the PI marks as no longer needed
(recorded in the plan's revisions) and append a correction step, and the plan
is finished when the Chat run ends. Chat plans are part of the plan history,
plan files and analysis record, but round report chapters exclude them.
User-requested supplementary analyses get the same treatment (`supp-NNN`): their plan is
opened right before the request's executor run and finished when that run ends or is
interrupted. The plan panel shows a running Chat or supplementary plan and returns to
the workflow plan when it finishes; side plans a previous process left open are finished
when the session is next loaded from disk, imported, or restored from a decision
snapshot.
Snapshot restore adopts the finished plans of the source lineage: the restored
state records the inherited lineages on `AnalysisState.plan_ancestor_lineages`,
and those plans stay visible in the plan panel, plan downloads and analysis
record alongside the restored session's own plans.
The approved plan currently being executed is named by `AnalysisState.execution_plan_key`;
its text lives in the plan document, and the plan document also carries the runtime state
of that execution (the AnnData source preparation and the bioinformatics run and
settlement scopes). There is no separate plan carrier object.
Sessions created before 0.69.2 (a current
`scai_version` older than 0.69.2, or a restored snapshot whose source version is
older) are read-only: they can be viewed, exported or deleted, but run/resume,
chat delegation, headless start, partial-report approval and report generation
are refused.

Sessions from earlier releases still load after the 0.69.8 cleanup. Fields removed from the model schemas (the JSON `current_plan`, scoring plans, method decisions, post-execution reviews and their follow-up handoff chain, plan-scope and foundation records) are ignored on load, and persisted literal values such as the `post_execution_review` message type and the `figure_followup` executor run type remain accepted so stored history round-trips. Record-level plan-step fields (`plan_step_ids`, `plan_step_id`, `submitted_plan_step_id`, `pub_figure_plan_step_id`, `plan_requirement_key`, `figure_followup_task_id`) are kept as provenance for old sessions: new records leave them empty, and `backend/services/figure_provenance.py` still reads them during import, restore and reporting. The `plan_id`, `execution_purpose`, `plan_binding_status`/`plan_binding_reason` and `supervisor_binding_*` fields on the same records are written and read by current code. Resuming a figure-follow-up executor checkpoint is refused with an error stating that the run kind was retired in 0.69.2.

Recorded plans are read-only context for later work. PI next-round
instructions, round synthesis, `consult_pi`, and Chat context receive the
session's plan history through `plan_book.history_prompt_section` — 6,000
characters for PI prompts and 4,000 for Chat; `consult_pi` excludes the plan it
is currently discussing so the newest plan text is not duplicated. Round report
chapters read the plan documents (Markdown truncated for the prompt) instead of
the retired JSON plan fields. Reports include `plans/<key>.md` and
`plans/analysis-record.md` for the session lineage and list them under Related
Reports & Downloads; `GET /api/session/{session_id}/plans/{filename}` and
`POST /api/session/{session_id}/plans/download` serve one plan or a zip bundle.
The full-report download rebuilds `history/` and `plans/` from the current
session state instead of reusing files staged in the report directory, so a plan
changed after report staging is still exported and the zip never contains
duplicate members.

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
`backend/utils/llm_client.py`. Failure diagnostics resolve the calling agent's
configured model and endpoint through
`backend/utils/agent_identity.py:resolve_agent_model_identity`: provider lookups
fall back to the agent's own model and client, and diagnostic failures never
mask the original error.

The Python client supports session submission, completion monitoring, and export
downloads; see its [README](../clients/python/README.md). Routine decision gates
use `analysis.round_wait_seconds` (default 300). Exceptional LLM failures use a
separate recovery policy: the first two dialogs retry automatically and the
third waits for an explicit action. Annotation-tool failures require an explicit
Retry, Skip, or Terminate choice. These recovery paths do not change the routine
wait setting.

An in-process failure caught by the bioinformatics node releases its execution
request before the exception propagates, so an automatic retry re-enters the
node without the unacknowledged-request gate. That gate remains for a request
left in flight by a process crash, where the outcome is genuinely unknown.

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

Bioinformatics tools register scores, sample counts, findings, tables, and figures
alongside their execution identities; plans are written and ticked in the plan
document, not registered as evidence records. Execution receipts, tables, and
findings keep no plan-step references: their scientific meaning is read from the
plan document, and finding-evidence linkage is mechanical. Preserve the execution
identity through persistence and report assembly. A completed execution proves
that code ran; scientific sufficiency requires separate review. Retain older
scores and plan documents so the PI can assess the full record.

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

Session saves are throttled: rapid state changes coalesce, while completion
statuses (including plan review, species resolution, and stopped) force an
immediate write. A trailing write is scheduled after a throttled save, and
shutdown flushes pending trailing saves before the process exits. A completed
durable write discards any pending trailing save, and trailing/shutdown flushes
read the pending state only after taking the session's lifecycle lock, so an
older captured state cannot overwrite a newer save. Pausing first
persists the paused status; if the runtime save exceeds its bounded wait, the
pause reports it as pending, the save continues in the background, and the
analysis can resume without waiting for it. Runtime save writes log a phase
(`dump`, `digest`, `commit`, `publish`, `done`) so a stalled save can be located.
While the executor waits at a human gate it releases its turn lock so
supplementary work or a pause can proceed; `released_turn_lock` snapshots
`AGENT_RUN_FIELDS` (code history, analysis context, plan tick state, and the
related per-run fields) and restores them when the outer turn reacquires the
lock, so nested supplementary runs cannot leak their state into the outer turn.

The same transaction pairs a generation with notebook metadata, a SQLite backup
of the LangGraph checkpoint, and the Bioinformatics step checkpoint when present.
These copies live under `<session>/states/generation/<revision>/`. When live
state has advanced beyond a committed runtime dump, continuation can restore
this pair and disclose the rollback through `runtime_persistence.pair_restore`.
Retirement remains the fallback when no usable pair exists. `session.json`, the
notebook itself, and workspace files have separate write paths; the paired
checkpoint carries the corresponding analysis state.

Recover starts from the paired checkpoint state (`merge_recover_state` in
`backend/services/generation_pair_state.py`), so the restored session's progress
fields — including `current_round`, `round_results`, `code_history`,
`analysis_log`, and `publication_figures` — match the restored kernel and graph
position. `_RECOVER_USER_INPUT_FIELDS` (`chat_messages`,
`chat_analysis_reviews`, `realtime_messages`, `data_files`, `human_messages`)
always comes from the live session, because user input and its visible history
are not part of the kernel namespace. `chat`-stage plan documents always come
from the live session, because they pair with `chat_analysis_reviews`; Chat steps
ticked after the saved revision are reopened in either case.
`_RECOVER_DECISION_FIELDS` (annotation state and record, plan documents and
active/execution keys, direction selections and records,
`final_report_requested`, species fields, and pending human input and uploads)
come from the live session only when `same_recover_stage` holds for
`current_round`, `analysis_phase`, and `integration_cycle`. In that same stage,
plan steps ticked after the saved revision are reopened with a
`Rolled back on recover (runtime revision N)` line and listed in
`pair_restore.rolled_back_steps`. When the save point is in an earlier stage, all
decisions follow the pair, only Chat plan steps can be reopened, and
`pair_restore.decisions_kept` is false; the runtime banner then explains that
decisions and unprocessed input made after the save point were rolled back too.
The merged state is saved and its plan files re-rendered before the paired
runtime is restored.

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
an earlier revision eligible for publication. Revision tasks are matched by the
figure's logical id (the `logical_figure_id` argument, else the figure name); a
figure never joins another figure's task.

A publication figure records provenance schema v3 when it cites a current ordinary
execution receipt; v3 binds the figure to that receipt (round, lineage, preparation,
generation) and takes its purpose from the receipt, so plan-step linkage is no
longer part of the figure contract. Schema v2, which encoded plan-step binding, is
revalidated only for figure records written before 0.69.5 (see
`backend/services/figure_provenance.py`). Offline re-rendering of an existing
report (`backend/regenerate_report_html.py`) keeps the technical-review notice for
figure-layout and report observations; retired post-execution review records in
stored reports are ignored.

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
