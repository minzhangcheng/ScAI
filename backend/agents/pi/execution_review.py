"""PI model judgements for chat runs.

Composed into PIAgent. Both judgements are written to fail soft: an
unparseable answer returns {} and the caller proceeds as if nothing was
proposed.
"""
from typing import Any, Dict, List, Optional
import json
import logging

from ...models.schemas import AnalysisState

logger = logging.getLogger(__name__)

# Prompt-side cap on every enumerated list. The review is a triage over a handful
# of audit facts; a longer list buys no accuracy and crowds out the instructions.
_MAX_PROMPT_ITEMS = 12
_MAX_PROMPT_ITEM_LEN = 400

# The name inventory is the one block where breadth beats brevity: a task that
# names an identifier the session does not hold is dead on arrival, and the
# executor's budget is spent finding that out. Capped per category rather than
# in total so a wide `obs` cannot crowd out the score names.
_MAX_NAMES_PER_CATEGORY = 60
_MAX_NAME_LEN = 80


class ExecutionReviewMixin:
    """Chat source selection and execution review."""

    async def select_chat_adata_source(
        self, request: str, inventory: Dict[str, Any], catalog: str,
        previous_source: Dict[str, Any], correction: str = "",
    ) -> Dict[str, Any]:
        """Choose the scientific source for one Chat analysis before execution."""
        prompt = f"""Select the AnnData source for this Chat request before Bioinformatics executes code.

Request and delegated task:
{request}

Live kernel AnnData inventory (observed now):
{json.dumps(inventory, ensure_ascii=False)[:16000]}

Registered source catalog:
{catalog or '(none)'}

Previously recorded working source (verify against the live inventory):
{json.dumps(previous_source, ensure_ascii=False)[:2000]}

If the task uses only non-AnnData results (for example a bulk table), set
uses_adata=false and adata_source=null. Otherwise choose the object that
matches the user's task and its analysis lineage. Reuse a
matching live object by choosing mode=current and its exact variable name; this
does not reload data. To use a registered checkpoint or live binding instead,
choose checkpoint_copy, checkpoint_branch, live_binding, or promote_live and
provide its exact catalog ID. Choose load_registered_inputs=true only when the
task requires loading new registered inputs rather than reusing any live AnnData.
If an AnnData source is scientifically ambiguous, set uses_adata=true,
explain the ambiguity in rationale, and return no selection; do not guess from
a variable name alone.

Return only JSON:
{{"uses_adata": true, "adata_source": {{"mode": "current",
"checkpoint_id": null, "live_binding_id": null}},
"active_adata_var": "exact live variable name or null",
"load_registered_inputs": false, "rationale": "scientific reason"}}
Replace mode with exactly one of current, checkpoint_copy, checkpoint_branch,
live_binding, or promote_live. Fill only the ID required by that mode.
For an ambiguous source, use adata_source=null and active_adata_var=null.
{correction}
"""
        response = await self.chat_without_history(prompt)
        parsed = self._safe_parse_json(response, default={})
        return parsed if isinstance(parsed, dict) else {}

    async def review_chat_execution(
        self, request: str, evidence: str, remaining_steps: int,
        remaining_revisions: int,
    ) -> Dict[str, Any]:
        """Review a Chat request against executed evidence, not round plans."""
        prompt = f"""Review the completed Chat analysis before its final answer.

Current user request and PI delegation details:
{request}

Execution evidence and review history:
{evidence}

The latest original user request is authoritative. PI delegation details and
earlier Chat requests cannot expand it. Compare execution against that user
request, including requested deliverables, output count, and constraints on
reusing existing data and annotations. Flag repeated historical tasks or extra
outputs outside that scope even if every delegated task completed successfully.
Disclose any scope overrun; do not request repeating valid work or performing
more out-of-scope work to correct it.

Assess whether the original question was answered, whether code and outputs
support the claims, and whether figures represent the computed results. Check
numerical logic, method assumptions, circular reasoning, uncertainty, and any
disagreement between records and narrative. Treat Supervisor feedback as advice.
Distinguish failed, unattempted, unsupported, and completed analyses. Do not
assume that successful execution or a visually acceptable figure establishes
scientific validity. Unreviewed figures are not visually approved. Earlier
findings may have been superseded; cite the relevant execution/figure identities.

You own the scientific decision. Choose accept, limited, or revise. Negative or
ambiguous results are valid outcomes; do not request work to obtain a preferred
conclusion. For revise, provide one actionable instruction restricted to this
request and existing inputs. Preserve prior evidence; correct or supplement only
what is needed. Do not restart the whole analysis or expand the research scope.
For revise, list in drop_steps the unticked Chat plan steps that the correction
makes unnecessary; ticked steps cannot be dropped.
Remaining shared execution steps: {remaining_steps}.
Remaining correction cycles: {remaining_revisions}.
If no correction budget remains, disclose unresolved issues; do not imply repair.

Return JSON:
{{"decision": "accept|limited|revise", "rationale": "reason",
  "issues": ["issue with evidence reference"],
  "revision_instruction": "instruction, only for revise",
  "drop_steps": [pending Chat plan step numbers no longer needed, only for revise],
  "limitations": ["limitation to disclose in the final answer"]}}
"""
        unavailable = {
            "decision": "unavailable", "review_unavailable": True,
            "rationale": "PI execution review was unavailable or unparseable.",
        }
        try:
            response = await self.chat_without_history(prompt)
            data = self._safe_parse_json(response, default={})
            if not isinstance(data, dict) or data.get("decision") not in {
                "accept", "limited", "revise",
            }:
                return unavailable
            if not isinstance(data.get("rationale"), str):
                return unavailable
            for key in ("issues", "limitations"):
                if not isinstance(data.get(key, []), list) or any(
                    not isinstance(item, str) for item in data.get(key, [])
                ):
                    return unavailable
            if data["decision"] == "revise" and (
                not isinstance(data.get("revision_instruction"), str)
                or not data["revision_instruction"].strip()
            ):
                return unavailable
            cleaned = {key: data[key] for key in (
                "decision", "rationale", "issues", "limitations", "revision_instruction",
            ) if key in data}
            if isinstance(data.get("drop_steps"), list):
                cleaned["drop_steps"] = [
                    step for step in data["drop_steps"]
                    if isinstance(step, int) and not isinstance(step, bool)
                ]
            return cleaned
        except Exception:
            logger.warning("Chat PI execution review failed", exc_info=True)
            return unavailable
