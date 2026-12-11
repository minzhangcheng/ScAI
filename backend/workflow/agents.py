"""Agent node methods: pathology, bioinformatics, biochemistry, literature."""
import asyncio
import hashlib
import json
import logging
from typing import Any, Dict, List, Optional, TYPE_CHECKING

from ..models.schemas import AgentType, AnalysisPhase, AnalysisStep, MessageRole, TaskStatus
from ..utils.llm_client import UpstreamExhaustedError
from ..utils.mechanism_policy import MECHANISM_EVIDENCE_POLICY
from ..utils.expression_contract import record_round_start
from ..agents.bioinformatics_agent import _evidence_gate_record, count_saved_figures
from ..agents.bioinformatics.exploration_diagnostics import (
    ensure_exploration_diagnostic_figure,
)
from ..agents.bioinformatics.stage1_baseline_figures import (
    ensure_stage1_baseline_figures,
)
from ..agents.bioinformatics.innovation_baseline_figures import (
    ensure_innovation_baseline_figures,
    should_render_innovation_baselines,
)
from ..services.sample_design import sequencing_design_instruction
from .helpers import _get_task_text, _has_stage1_keyword, _normalize_tasks, cache_hit, cache_invalidate, cache_store, decide_bioinfo_post_execution, MAX_EXECUTION_REVISION_ATTEMPTS, consume_execution_revision_attempt, ensure_execution_attempt_id, execution_revision_budget, last_execution_attempt_id, mark_execution_attempt_outcome, prepend_species, safe_pi_brief, STAGE1_KEYWORDS, WorkflowSupersededError
from ..utils.blob_store import BLOB_REF_PREFIX
from .retry import with_retry

if TYPE_CHECKING:
    from .state import WorkflowState
else:
    WorkflowState = dict

# Re-exported so `backend.workflow.agents.<name>` keeps resolving
# for existing importers and for tests that patch these by name.
from .agent_nodes.shared import (  # noqa: F401
    asyncio,
    hashlib,
    json,
    logging,
    Any,
    Dict,
    List,
    Optional,
    TYPE_CHECKING,
    AgentType,
    AnalysisPhase,
    AnalysisStep,
    MessageRole,
    TaskStatus,
    UpstreamExhaustedError,
    MECHANISM_EVIDENCE_POLICY,
    count_saved_figures,
    _get_task_text,
    _has_stage1_keyword,
    _normalize_tasks,
    cache_hit,
    cache_invalidate,
    cache_store,
    decide_bioinfo_post_execution,
    prepend_species,
    safe_pi_brief,
    STAGE1_KEYWORDS,
    BLOB_REF_PREFIX,
    with_retry,
    _reset_pi_instructions_for_stage2,
    _stable_code_hash,
    _STAGE1_INSTRUCTION,
    _MECHANISM_CAPTURE_INSTRUCTION,
    _build_exploration_instruction,
    _build_innovation_instruction,
    _build_stage2_instruction,
    build_phase_instruction,
)
from .agent_nodes import (  # noqa: F401
    ModalityNodesMixin,
    LiteratureNodeMixin,
    ProfilingNodeMixin,
)


import sys
from .agent_nodes import bioinformatics_node

logger = logging.getLogger(__name__)

# Cap on the executing agent's own follow-up suggestions passed to the PI.
_MAX_AGENT_SUGGESTIONS = 20
_MAX_AGENT_SUGGESTION_LEN = 600


class AgentNodesMixin(
    ModalityNodesMixin,
    LiteratureNodeMixin,
    ProfilingNodeMixin,
):
    """Mixin providing agent-node execution methods. Composed into SingleCellAnalysisWorkflow."""

    @staticmethod
    def _collect_agent_suggestions(result: Dict[str, Any]) -> List[str]:
        """The executing agent's own follow-up suggestions.

        `report_findings` carries a `suggestions` array in every real call and the
        fixed-key result dict dropped it, so the PI never saw what the agent that
        ran the analysis thought was left undone. Read it back off the analysis log.
        """
        suggestions: List[str] = []
        seen = set()
        for step in result.get("analysis_log") or []:
            if isinstance(step, dict):
                if step.get("step_type") != "report_findings":
                    continue
                items = step.get("findings_suggestions") or []
            else:
                if getattr(step, "step_type", "") != "report_findings":
                    continue
                items = getattr(step, "findings_suggestions", None) or []
            for item in items:
                text = str(item or "").strip()
                if not text or text in seen:
                    continue
                text = text[:_MAX_AGENT_SUGGESTION_LEN]
                seen.add(text)
                suggestions.append(text)
                if len(suggestions) >= _MAX_AGENT_SUGGESTIONS:
                    return suggestions
        return suggestions

    @with_retry("bioinformatics_analysis")
    async def _bioinformatics_analysis(self, state: WorkflowState) -> WorkflowState:
        bioinformatics_node.bind_facade(sys.modules[__name__])
        return await bioinformatics_node.run_bioinformatics_analysis(self, state)



    
