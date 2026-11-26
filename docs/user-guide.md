# ScAI User Guide

This guide follows a typical analysis from study preparation through report review. It is written for biomedical researchers who want to use ScAI's coordinated AI agents while retaining control over scientific decisions.

## What ScAI Does

ScAI is a general-purpose, multi-agent analysis platform. It coordinates specialized agents to inspect uploaded data, propose an analysis plan, run analyses, consult literature, synthesize findings, and prepare reports. The workflow is iterative: agents present plans, annotations, candidate research directions, and round summaries at defined decision points where you can approve, revise, supplement, or stop the work.

Three **core agents** are required for the main workflow:

- **Co-PI** (internally the PI agent) coordinates the study strategy, reviews agent findings, and synthesizes conclusions. You are the PI; the Co-PI acts under the mandate you set.
- **Bioinformatics** performs computational analyses in the analysis workspace.
- **Literature** searches and summarizes relevant evidence.

Other agents are optional. For example, Pathology is useful when appropriate images are available, Biochemistry can evaluate relevant measurements or images, and Painter can create a graphic abstract. Their usefulness depends on your data and whether a suitable model has been configured for each agent.

ScAI supports exploration and follow-up analysis, but it does not replace scientific judgment. Treat generated interpretations, cell labels, literature summaries, causal proposals, and candidate mechanisms as hypotheses that require review. **AI interpretation is not experimental validation.** Confirm important claims with appropriate statistics, source literature, orthogonal assays, and prospective experiments.

## Before You Start

Prepare the scientific context and data before creating an analysis:

1. Write a concise research question and identify the primary biological comparison.
2. Record the organism, tissue or biological system, assay type, experimental conditions, controls, batches, and known covariates.
3. Decide which files belong to each experimental group and sample. Use unambiguous file names where possible.
4. Check that files are complete, readable, and de-identified as required by your institution and study protocol.
5. Identify expected positive and negative controls, known marker patterns, and important technical limitations.
6. Obtain API credentials for the model providers you intend to use.

Do not impose a universal quality-control threshold simply because it is common in another study. Suitable filters depend on the assay, platform, specimen quality, experimental design, expected biology, and observed data distributions. Ask the Bioinformatics agent to show QC distributions and justify proposed filtering choices in the context of your study.

## Configure API Access

Open **API Settings** before starting an analysis. Enter credentials only for providers you are authorized to use, then select **Save Config**. The available models depend on the configured provider access.

![API Key Settings for model provider credentials](images/api-key-settings.png)

Complete the fields as follows:

- **Default LLM Server**: enter the base URL of an OpenAI-compatible model service, including the API version path required by that provider. Use the address supplied by your institution or model provider.
- **API Key**: enter the credential for the default model service. Use the eye icon only when you need to verify the value, and do not expose keys in screenshots, reports, or shared screen recordings.
- **PubMed Email**: enter a monitored contact email for NCBI E-utilities requests. This field is used for literature retrieval, not for user login.
- **Proxy Server**: complete this optional field only if your organization requires an HTTP/HTTPS proxy for external API requests.

After saving:

1. Check that models can be entered for all three core agents: Co-PI, Bioinformatics, and Literature. Model identifiers are free-text, provider-specific values; ScAI does not enumerate every model available to your account.
2. When you select **Start Analysis**, ScAI validates the configured service and credentials. If validation fails, use **Reconfigure API Key** to correct the settings. **Ignore Error** bypasses only the preflight check and may lead to model-call failures later.
3. If you plan to use an optional agent, confirm that an appropriate model is available for it too.
4. Follow your organization's data-governance rules when choosing external model providers, particularly for sensitive or controlled data.

An empty model selection disables an optional agent. A missing model for a core agent prevents that part of the workflow from proceeding and may open a failure decision dialog.

## Create an Analysis

From the workspace, select **New Analysis** to create a study session.

![New Analysis entry point](images/new.png)

Provide a clear title and research objective. A useful objective states:

- The biological system and organism.
- The groups or conditions to compare.
- The central question or endpoint.
- Important constraints, known confounders, or expected outputs.

Prefer a focused objective such as “Characterize cell-state differences between the defined treatment and control groups while accounting for donor and batch structure” over a broad request such as “Analyze everything.” ScAI may suggest additional directions later, so the initial objective should establish priorities without prespecifying the answer.

Set **Round Wait Time** according to how closely you want to supervise the analysis:

- **No wait** automatically continues when a round finishes and does not provide a routine feedback window.
- A positive countdown opens a time-limited feedback window. The countdown comes from the server, so typing or adding a file does not extend it. Use the session **Pause** control when you need to stop the clock.
- A manual-wait option, when selected, keeps the workflow at the feedback gate until you act.

Use the manual-wait option when a decision must remain open until an expert responds. `Round Wait Time` also affects timed plan and feedback dialogs, so do not choose **No wait** for a study that requires approval at every decision point. Pausing the session freezes the remaining server time; resuming continues from the same remainder.

## Define Experimental Groups and Upload Data

Define the experimental groups before assigning files. Group labels should reflect the actual study design, not conclusions you expect the analysis to produce.

For each group:

1. Enter a unique, descriptive group name.
2. Set the sample count to match the independent biological samples represented by the uploaded data.
3. Add groups for controls, treatments, time points, genotypes, or other primary design factors as appropriate.
4. Preserve batch, donor, subject, and pairing information in the metadata or study description.

Then upload each file in the relevant data section. For files that participate in experimental comparisons, assign the correct **group**, **sample**, and **data type**. Use **No group distinction** or **No sample distinction** only when that distinction genuinely does not apply or cannot be recovered. Verify every assignment before proceeding; incorrect sample-to-group mapping can invalidate downstream comparisons.

![Experimental groups and data upload controls](images/data-upload.png)

Practical upload guidance:

- Upload supported analysis-ready files whenever possible, together with metadata needed to interpret them.
- Keep biological replicates distinct. Do not label technical files as independent biological replicates.
- For multimodal studies, make the relationship among sequencing, pathology, biochemical, and metadata files explicit.
- Use the custom data-type field when the predefined choices do not accurately describe a file.
- Do not upload a file merely because it is available. Include data that can be interpreted within the experimental design and governance constraints.

The upload controls are specific to each section. Pathology accepts common research-image formats shown in the interface. Sequencing options and accepted formats change with the selected data type; for example, the single-cell selector shown above accepts analysis-ready `.h5ad` or 10x `.h5` data. Bulk matrices and other supported modalities expose their own file choices. Biochemical inputs can be entered as structured measurements or uploaded as tables, spreadsheets, text, or images. Always follow the formats displayed by the selected upload control rather than renaming an incompatible file.

## Configure Agents

Open **Agent Settings** after the analysis has been created and the data types are known.

![Per-agent model and behavior settings](images/agent-settings.png)

Configure agents with the following priorities:

1. Assign models to the **Co-PI**, **Bioinformatics**, and **Literature** core agents.
2. Enable optional agents only when relevant data are present and a suitable model is configured.
3. Review each agent's prompt and temperature only if your study requires a deliberate change from the defaults.
4. Enable vision capabilities only for agents and models expected to inspect images.
5. Configure the **Supervisor** model if you want independent review of the Co-PI's decisions.

Controls differ by agent. Review the controls that are displayed for the selected agent:

- **Model**: enter the exact model identifier exposed by the selected provider. Model names are provider-specific.
- **Vision Support**: where this switch is displayed, enable it only when the selected model accepts image input and the agent must inspect images. Co-PI vision can support figure review. Pathology requires a vision-capable model for slide interpretation, although its card does not use the same separate Vision Support switch.
- **LLM Server / API Key**: leave the per-agent override closed or empty to use the default API configuration. Expand it when one agent must use a different provider, endpoint, or credential.
- **Temperature**: lower values generally favor consistent analytical output; higher values permit more variation. Use the defaults unless there is a documented reason to change them.
- **System Prompt**: this defines the agent's role and constraints. Changes can alter scientific behavior, so record and review every customization. Select **Reset** to return the selected agent to its default settings and **Save** after an intended change.

The Literature agent uses dedicated literature and retrieval settings rather than all of the standard model controls shown for other agents. Review its PubMed and deep-research configuration separately.

Use conservative settings for analytical work when reproducibility and precise instruction following are important. Higher creativity does not make a result more biologically correct. If you customize a prompt, keep it domain-neutral enough to test alternatives rather than forcing a favored mechanism or diagnosis.

Before starting, verify this minimum configuration:

| Agent | Role | Requirement |
| --- | --- | --- |
| Co-PI | Strategy, review, synthesis, and research-direction decisions | Core; select a model |
| Bioinformatics | Computational analysis and figures | Core; select a model |
| Literature | Evidence search and contextualization | Core; select a model |
| Pathology | Image-based pathology assessment | Optional; use only with relevant images and a capable model |
| Biochemistry | Indicator and image interpretation | Optional; use only with relevant measurements or images |
| Painter | Graphic-abstract generation | Optional; requires a compatible image-generation model |
| Supervisor | Reviews Bioinformatics steps, supports detailed reporting, and performs optional independent review | Optional; required for independent review |
| Technique | Looks up installed package APIs and summarizes technical errors | Optional; a fast general model is usually sufficient |

## Set the Research Mandate and Autonomy

In the session sidebar, select the edit (pencil) icon, then **Research mandate & autonomy**. The mandate states what the Co-PI may decide and when it must ask you. It is saved with the session; a change applies from the next decision point and does not alter a question that is already open.

- **Objective**: prefilled from the analysis objective. Keep it specific; the Co-PI cites it when an action would change the study's aim.
- **Constraints**: standing requirements, such as preserving pairing or reporting a specific comparison.
- **Red lines**: up to 20 rules, each with a short id. The Co-PI must ask for your authority before crossing one.
- **Reserved decisions**: gates that always wait for you: plan review, annotation, direction, round acceptance, and integration.
- **Autonomy**: see the table below.
- **Judgement escalation timeout**: how long a judgement question waits before its recommended option may apply. In tiered mode, `-1` waits indefinitely, `0` applies at once, and a positive value is a countdown in seconds. In legacy mode the default `-1` uses the round wait. Manual mode never applies a timer.
- **Extra cycles**, **Direction-round limit**, and **Active execution limit**: the run budget. The default is 3 extra cycles; empty limits are unlimited. Active time excludes time spent waiting for you.
- **Allowed excluded samples / groups / regroupings**: cohort changes the Co-PI may accept without asking, one exact label per line. Any other cohort change waits for you.

| Autonomy | Behaviour |
| --- | --- |
| **Legacy** (default) | Keeps your round wait. The mandate applies only to plan review and revision, where cohort changes, reserved decisions, and authority questions still need your explicit answer; other reservations are marked ineffective. |
| **Manual** | Every gate waits for you; no timer runs. |
| **Tiered** | The Co-PI decides judgement questions within the mandate, or applies its recommendation when the timeout expires. Reserved decisions, authority questions, and hard triggers always wait for you. |

### Independent Supervisor review

The same sidebar panel has **Independent Supervisor review (prospective)**. When it is on, the Supervisor checks the Co-PI's annotation, stage 1 close, direction, and core-claim decisions before they are applied. If the Supervisor does not agree, or no Supervisor model is configured, the decision comes to you instead of being applied automatically. The setting affects only decisions made after it is turned on.

## Start and Monitor Analysis

Open the analysis view, review the objective, groups, uploaded files, and agent configuration, then select **Start Analysis**.

![Analysis workspace before and during execution](images/analysis.png)

ScAI progresses through coordinated stages. Early exploration generally emphasizes data inspection, QC, clustering, and annotation; later rounds investigate selected directions and integrate evidence. The exact work depends on the available data and approved plans.

While the analysis runs:

- Watch the status and agent activity rather than assuming a long-running step has failed.
- Review generated figures and findings as they appear.
- Respond to decision dialogs promptly, especially when low-confidence results require manual review.
- Keep the analysis page available if you want to follow real-time progress; reconnecting should reload the current session state.

**Pause** and **Stop** have different meanings:

- **Pause** temporarily holds workflow progress at cooperative checkpoints. Use it when you need time to inspect an issue or adjust settings, then resume the same analysis.
- **Stop** ends the active analysis rather than temporarily holding it. Depending on the dialog, you may be able to terminate immediately or stop and summarize completed work. Review the wording before confirming because stopped work does not resume like paused work.

If Pause cannot acquire the executor in time, the analysis continues and you can try again. If the session pauses with a runtime checkpoint warning, it stays paused. A session-state save failure restores the previous state. Check the displayed status before you resume.

### Respond to model or agent failures

If an upstream model provider returns an error, a connection fails, or a model produces unusable output, ScAI may pause the analysis and open a failure decision dialog.

![Model failure details and recovery actions](images/error_processing.png)

Check the **Agent**, **Model**, and **LLM Server**, then expand **Error Details** to identify the cause. The screenshot shows an incomplete plan JSON response; provider availability, credentials, and output-format problems require different corrections. The dialog title can vary with the failure type, for example **LLM Call Failed** or **Invalid Model Output**.

Choose the appropriate action from those offered:

- **Retry** reruns the failed operation. Use it for a transient provider or connectivity problem, or after correcting the relevant agent settings.
- **Modify Agent Settings** opens the configuration needed to correct a model, endpoint, credential, or disabled core agent. Save the correction before returning to retry the step.
- **Skip** continues without that operation's result. Use it only if the missing contribution is nonessential, and record the resulting limitation.
- **Terminate Analysis** ends the workflow. Use it when continuing would be scientifically invalid, unsafe, or unnecessarily costly.

These failure decisions do not use the routine **Round Wait Time** to automatically skip a failed operation. ScAI may first make a limited number of automatic retries for retryable failures; unresolved failures then wait for an explicit user action. Closing the dialog leaves the failure unresolved; click the corresponding failure badge in the analysis controls to reopen it. Marker-resource and species-resolution dialogs may offer different actions; follow the specific dialog rather than assuming every failure has the same options.

## Human-in-the-Loop Decisions

Human review is part of the analysis, not an interruption to it. At each gate, compare the proposal with the study design, raw evidence, controls, and domain knowledge.

Decision cards share one layout: the question, **Why**, **Impact**, and **Recommended** (also marked ★ on its option), followed by up to four options. You can also type an answer in your own words; the Co-PI turns it into one supported action and may first ask one clarifying question (shown as **Clarify**).

The banner shows why you are being asked:

- **Host hard trigger**: a mandate or technical condition requires you, such as a reserved decision, an annotation or sample-count risk, or evidence that is not ready to close.
- **Authority required**: the Co-PI believes the action would cross a red line or change the objective.
- **Co-PI judgement**: a question the Co-PI could decide within the mandate.

Hard and authority questions have no countdown and cannot be delegated to the Co-PI; a hard wait also requires the confirmation checkbox. “Answer received” means your choice is saved but not yet applied. If a countdown expired while the session was offline, the card asks you to decide instead of applying the timer. Every applied answer appears in the [decision log](#review-and-restore-from-the-decision-log).

### Review the analysis plan

The **Plan Review** dialog shows the phase, round, and stage, followed by the plan document. A revised plan explains what changed, and a plan that changes the cohort shows its cohort declaration (excluded samples or groups, regrouping). You can also download the planning dialogue for a more complete audit trail.

![Plan Review dialog](images/plan.png)

Choose one of three actions:

- **Approve** accepts the displayed plan and continues.
- **Modify** opens a feedback field. State exactly what should change and why, such as preserving a pairing variable, comparing a specified contrast, or adding a sensitivity analysis.
- **Skip** proceeds without requiring plan approval. Use it deliberately; it does not mean that the plan has been scientifically endorsed.

![Providing feedback to modify an analysis plan](images/plan-modify.png)

Plan Review normally includes a server-owned countdown. There is no separate browser pause; pause the session if you need to stop the clock, and resume to continue from the remaining time. If the deadline expires without an action, ScAI uses the dialog's automatic skip behavior. When the plan needs a decision the mandate reserves for you or changes the declared cohort, Plan Review becomes a hard wait: no countdown, skip is unavailable, and you must confirm the change when approving. Use manual wait, and respond before any deadline, when the plan contains decisions that require expert review.

If the workflow was offline when a timed plan expired, reopening it asks you to decide. The current plan text, trigger and confirmation belong to the same presentation. You can request a change or ask a question at a hard wait. To approve it, acknowledge the displayed trigger and click **Approve**. You can also **Pause** the session from the dialog or choose **Stop** to end it.

“Answer received” means your choice has been saved. The plan is approved when the workflow applies that choice. If application needs another attempt, retry the saved answer. To choose differently, withdraw the pending answer and submit the new choice on the refreshed plan. If a supplementary request opens a newer question, your draft is retained. Review that question and click again to submit.

### Confirm cell annotations

For single-cell workflows, ScAI pauses at **Cell Annotation Confirmation** before using labels downstream.

![Cell Annotation Confirmation table](images/cell-annot.png)

Review each cluster's proposed cell type, confidence, group or sample proportions, and key markers. Expand a cluster to examine alternatives and the reason for uncertainty; where available, also inspect validation evidence and reclustering recommendations.

![Annotation confidence, evidence, and alternative labels](images/cell-annot-detail.png)

You can confirm a cluster, edit its label, and then confirm all annotations. In the dialog, low-confidence clusters disable **Confirm All Annotations** until they have been reviewed. However, under **No wait** or after a finite server-side waiting period, the workflow may accept the Co-PI-proposed labels and continue without manual confirmation. Select manual wait when low-confidence labels must remain blocked for expert review. Editing or manually confirming a cluster stops the browser's automatic-confirmation timer for the current review.

![Editing a proposed cell annotation](images/cell-annot-modify.png)

Select **Request More Analysis** when the evidence is insufficient. This opens **Request Supplementary Analysis** while you are reviewing cell annotations.

![Requesting supplementary analysis during cell annotation review](images/addition_analysis.png)

Describe a bounded supplementary task, including the relevant cluster IDs and the question to resolve, such as comparing marker expression for two plausible labels, checking cluster-specific differential expression, or consulting relevant literature. Supplementary runs requested by the Co-PI automatically share the same additional-execution-cycle budget as ordinary follow-up batches; a request you submit directly is exempt from that cycle count but still stops when the wall-clock budget is exhausted. Select **Submit** to send the request; the Co-PI coordinates agents to perform the supplementary work and update the review report. **Cancel** returns to annotation review without submitting the request.

Reassess the updated evidence before confirming. Annotation labels remain analytical interpretations and should be validated independently when they support a central claim.

### Select research directions

After exploration, review the generated direction preview and supporting evidence.

![Preview of candidate research directions](images/direction-preview.png)

Compare options for biological relevance, evidence strength, feasibility, novelty, and fit with the original objective. Avoid selecting a direction solely because its narrative sounds compelling.

![Research direction options](images/direction-option.png)

Add adjustment notes to a proposed direction when its scope, comparison, or wording needs correction, or add a custom research direction when none of the candidates represents the intended question. Candidate text is not edited in place; notes are incorporated into follow-up planning. You can also select **Request More Analysis** when the available evidence is insufficient.

![Modifying a proposed research direction](images/direction-modify.png)

Select one or more directions and choose **Start Innovation Analysis** before follow-up rounds begin. Alternatively, choose **Let co-PI decide**. With **No wait**, or when a finite direction-selection timer expires, the Co-PI-decision path is used. The selected set and any notes determine where analytical effort is concentrated.

![Confirmed research direction selection](images/direction-selected.png)

After refreshing a paused session, choose **Resume** when you are ready to continue. If an answer or supplementary analysis was already accepted, the page can resume processing it. A supplementary analysis closes the original question and opens its successor when ready. If you see a species question again after a restart, answer it or choose **Skip** in the dialog. Some older sessions ask you to confirm the plan again when the saved approval cannot be verified.

### Give round feedback

At the end of a round, the **Round Feedback** dialog presents the Co-PI summary, key findings by agent, and any requests for additional data.

![Round summary and feedback controls](images/round-summary.png)

At this gate you can:

- Enter guidance for the next round, including corrections, priorities, alternative explanations, or requested sensitivity analyses. Supplementary analysis shares the round's additional-execution-cycle budget, and the request controls are disabled when the wall-clock budget is exhausted.
- Upload supplementary data and assign each file to the relevant agent, group, sample, and data type.
- Continue without guidance using the skip/continue action.
- Stop immediately, or stop and summarize completed work when that option is offered.

Choose **Continue** without feedback to submit an empty round answer. While the answer is marked as received, you can withdraw it and edit the saved draft. Uploaded data files take effect when the workflow applies the answer.

The countdown is owned by the server; typing, adding a file, or opening this dialog does not pause it, and there is no local timer pause. Pause the session to freeze the remaining time. **No wait** continues immediately. With a finite wait, expiry continues without unsent guidance or files. Before sending supplementary data, verify its sample identity and target agent.

### Review batch results

Each analysis plan runs in batches, and the Co-PI reviews each batch before the next one starts. The **Batches** card in the analysis panel shows each batch's plan version, status, review action and reviewer, any cohort declaration, and cycles used.

When a batch review needs you, the card offers the Co-PI's options, such as continuing, requesting changes, closing with limitations, or stopping. If you request changes, state the correction precisely; the next batch is built from it. When the work is usable but incomplete, close with limitations rather than continuing as if it were complete. Timers follow the rules above and never accept a cohort change or a budget extension for you.

During a batch, the Bioinformatics agent may pause to ask a question. You can continue with guidance, stop, or request a plan revision.

### Review integration choices

After a batch of research directions, ScAI may synthesize cross-direction evidence and ask whether to continue with integration candidates or finalize the analysis.

![Integration research-direction selection and report controls](images/integrate.png)

Select **View Integration Report** when available to review the synthesis before choosing the next action:

- **Continue with Selected**: check one or more candidate directions, then continue with those directions.
- **Write Report**: finalize the current analysis and proceed to reporting.
- **Let co-PI decide**: ask the Co-PI to decide whether to continue or finalize.

If the integration countdown expires, the Co-PI-decision path is used. Treat cross-direction links as hypotheses unless the data and external evidence establish otherwise.

### Respond to a run-budget limit

The run budget counts active execution only; time spent waiting for you, paused, or in review is not charged. When the direction-round or active-time limit is reached, the run waits at a budget question:

- **Extend direction rounds by one** or **Extend wall-clock time by 30 minutes**, for whichever limit was reached.
- **Accept the budget limit and report stored work**.
- **Stop and report stored results**.

When the extra-cycle limit is reached, the batch review offers a one-cycle extension instead. Extensions are never granted automatically, and changing the base budget in the mandate does not carry an earlier extension forward.

### Review and restore from the decision log

The **Decision log** panel in the analysis controls lists applied gate answers, newest first, with the gate, round and stage, actor (**You (PI)**, **Co-PI**, or **Timer**), mandate mode and version, action, and rationale. Batch reviews are listed below.

If an entry has a decision snapshot, **Restore before this decision** creates a new session waiting at that gate, as described in [Go back to an earlier decision](#go-back-to-an-earlier-decision). The original session is unchanged.

### Go back to an earlier decision

> **Status: Experimental.** Snapshot capture and restore may be unstable and can change
> between versions. Do not rely on snapshots as a backup of important data.

If your administrator enabled snapshots, the analysis panel lists a restore point taken immediately before each decision above: confirming the cell annotation, choosing a research direction, choosing again after integration, and accepting a round.

Open **Analysis** and expand **Decision snapshots**. The header shows the snapshot count and total disk usage; each entry shows its round, decision point, capture time, size, and importance rank.

![Decision snapshots in Analysis with restore and delete controls](images/snapshot.png)

**Restore into a new session** opens a copy of the analysis as it stood just before that decision, waiting at the same dialog so you can answer differently. The session you are looking at is not changed, keeps running, and keeps all of its snapshots — so you can try a second direction without giving up the first.

Wait for the new session to be created and opened, then review the decision dialog and submit your choice. If the list shows **Restored into** links, use them to reopen sessions previously created from that snapshot.

Select **Delete** beside a snapshot to remove that restore point when it is no longer needed. Deletion is immediate, and that snapshot can no longer be used for restoration. The current analysis, other snapshots, and sessions already restored from it remain available.

Three things a restored session does not have. It carries no reports; those belong to the run that produced them, and the restored copy has not reached that point. It may be missing values the original could not serialise, which the list shows as a count. And whatever automatic skip time the original was running under, the restored session waits for you rather than deciding on its own.

Snapshots are not part of an export, and they are never created on request — each one is taken automatically, before its decision. The list labels each snapshot's importance rank (`1` is highest). If disk space runs short, give up lower-importance round-acceptance points before direction choices, and keep the round 1 cell annotation longest.

## Review Results and Reports

Open **Results** to inspect completed outputs, figures, summaries, and direction-specific findings.

![Results workspace with analysis outputs](images/result.png)

Review results from evidence to interpretation:

1. Confirm which samples, groups, and contrasts contributed to each output.
2. Inspect QC distributions, excluded observations, and warnings.
3. Check figure labels, units, legends, denominators, and statistical methods.
4. Distinguish direct observations from agent interpretation and literature-derived context.
5. Compare claims across agents and note disagreements or missing evidence.
6. Revisit the approved plan and human decisions when interpreting why an analysis was performed.

The brief summary provides a compact synthesis of the question, approach, and main findings. Use it for orientation, then trace important statements back to detailed results and figures.

![Brief result summary](images/result-brief-summary.png)

If configured, the graphic abstract provides a visual synopsis. Check every label and depicted relationship; a generated illustration can simplify, overstate, or misrepresent the evidence.

![Generated graphic abstract](images/result-graphic-abstract.png)

Open **Report** for the available report variants and downloadable outputs.

![Reports panel](images/report.png)

Before sharing or citing a report:

- Verify that the methods match the actual analysis and approved modifications.
- Check references against the original publications.
- Confirm numerical claims directly from tables, figures, or reproducible outputs.
- State limitations introduced by skipped agents, failed steps, missing modalities, uncertain annotations, or incomplete metadata.
- Separate exploratory associations from validated mechanisms and causal conclusions.
- Have an appropriately qualified researcher review the final scientific interpretation.

## Discuss Results and Request Follow-up Work in Chat

Open **Chat** in the current session to ask the Co-PI about the analysis, clarify findings, or request follow-up work based on existing results. You can also use it after the main analysis has completed.

![Chat workspace with a follow-up request and real-time agent activity](images/chat.png)

Describe the question, relevant results or figures, requested output, and any limits on the work. For example, ask the Co-PI to compare two interpretations, check a particular result, or prepare an additional figure from existing data. The Co-PI can answer directly or coordinate specialist agents when the request requires analysis.

Use the composer controls as follows:

- Enter your message and select **Send**, or press **Enter**. Use **Shift+Enter** for a new line.
- Use the paperclip to attach supplementary files. The **PI (auto-dispatch)** selector sets the default target for new attachments; you can choose a specialist and review each file's agent, group, sample, and data type before sending.
- Follow the conversation and the **Real-time Messages** panel to inspect agent activity and execution output. While a request is running, the red stop button can stop the current chat request.

Review any new findings and figures against the underlying evidence before using them in a report.

## Practical Checklist and Troubleshooting

### Pre-analysis checklist

- [ ] The research objective and primary comparisons are explicit.
- [ ] Groups, samples, replicates, pairing, batches, and covariates are correctly represented.
- [ ] Uploaded files are readable, de-identified where required, and assigned to the correct group, sample, and data type.
- [ ] Co-PI, Bioinformatics, and Literature each have a configured model.
- [ ] Optional agents are enabled only when supported by relevant data and suitable models.
- [ ] The research mandate records the objective, constraints, red lines, and decisions reserved for you.
- [ ] The autonomy mode and judgement timeout match how closely you intend to supervise the analysis.
- [ ] QC decisions will be based on study context and observed distributions, not universal thresholds.

### Decision-gate checklist

- [ ] Plan methods and contrasts match the study design.
- [ ] Manual wait is enabled when low-confidence annotations must remain blocked for expert review.
- [ ] Low-confidence annotations have been reviewed using markers, evidence, and alternatives.
- [ ] Supplementary requests are specific and answerable.
- [ ] Selected research directions are evidence-based and feasible.
- [ ] Round feedback records corrections, limitations, and next priorities.
- [ ] Batch results have been reviewed before the next batch starts.
- [ ] A timer will not make an unattended decision that requires expert review.
- [ ] Run-budget extensions are deliberate and recorded when a limit is reached.
- [ ] The decision log has been checked when reconstructing why an analysis changed direction.

### Final-review checklist

- [ ] Figures and statistics have been checked against underlying outputs.
- [ ] Literature citations and summaries have been verified at the source.
- [ ] Skipped or failed steps are disclosed as limitations.
- [ ] Observations, interpretations, hypotheses, and causal claims are clearly separated.
- [ ] Central conclusions have an appropriate independent validation plan.

### Troubleshooting

| Problem | What to check | Recommended action |
| --- | --- | --- |
| A core agent cannot start | Co-PI, Bioinformatics, or Literature has no usable model or credential | Use **Modify Agent Settings** or return to API Settings and Agent Settings, save the correction, then retry |
| An optional agent is absent | Its model is empty, unsupported, or irrelevant to uploaded data | Configure a suitable model only if the corresponding data and analysis are needed |
| A plan is scientifically incomplete | Missing contrast, covariate, control, method, or expected output | Select **Modify** and provide specific, testable feedback |
| Annotation confidence is low | Marker support, alternatives, uncertainty reason, proportions, validation evidence, and wait mode | Use manual wait; confirm or edit each low-confidence cluster; request supplementary analysis if evidence remains insufficient |
| Results appear driven by QC choices | Filters may not fit the assay or sample distributions | Inspect QC plots, request justification and sensitivity analyses, and avoid importing thresholds from unrelated studies |
| A round needs more context | Metadata or a relevant modality is missing | Add focused guidance or upload correctly assigned supplementary data in Round Feedback |
| An operation fails repeatedly | Provider availability, model access, or agent configuration | Choose **Retry** after correcting a transient/configuration issue, **Skip** with a documented limitation, or **Terminate** if continuation is invalid |
| You need time to review | The workflow is active but no termination is intended | Use **Pause**, inspect the issue, then resume |
| The analysis should end | Continuing is no longer useful or scientifically appropriate | Use **Stop**; choose immediate termination or summarization according to the offered options |
| A report claim seems too strong | The claim may combine analysis, literature context, and AI inference | Trace it to primary outputs and sources, revise the wording, and require independent experimental validation |
| A decision is expected but no card appears | The question may not be published yet, the page may be reconnecting, or this is a read-only legacy session | Wait or refresh. A legacy structured session cannot run new analysis; its results, reports, and exports remain available |
| A countdown is running but you need more time | The server owns the countdown; typing or scrolling does not pause it | Use **Pause** to freeze the remaining time, or change the judgement timeout for future gates |
| The run waits at a budget question | Active execution time or direction rounds reached the limit | Extend by the offered amount, accept the limit and report stored work, or stop |
| Independent review is unavailable | No Supervisor model is configured | Configure a Supervisor model for future reviews; the current decision waits for you |
| A decision cannot be restored from the log | The entry has no decision snapshot, or snapshots are disabled on this installation | Continue from the current session, or ask the administrator about enabling snapshots |

When in doubt, preserve the audit trail: record what you changed, why you changed it, what evidence supported the decision, and which uncertainty remains.
