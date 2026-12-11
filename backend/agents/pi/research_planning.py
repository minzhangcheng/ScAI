"""Plan review, plan-dialogue convergence, and per-agent task planning.

Moved verbatim out of backend/agents/pi_agent.py; composed into PIAgent.
"""
from typing import Dict, Any, List, Optional
import json
import re
import logging


# Configure logger
logger = logging.getLogger(__name__)
from ...models.schemas import AnalysisState, RoundResult, DATA_TYPE_SCRNASEQ
from ...services.sample_design import sequencing_design_instruction
from ...utils.formatting import loads_llm_json
from ...utils.llm_client import UpstreamExhaustedError

from .planning_response import (
    normalize_data_needs,
    normalize_supplementary_plan,
    normalize_user_plan_feedback_result,
)


class ResearchPlanningMixin:
    """Plan review, plan-dialogue convergence, and per-agent task planning."""

    async def plan_literature_search(
        self,
        *,
        topic: str,
        context: str = "",
        state: Optional[AnalysisState] = None,
        mode: str = "general",
    ) -> Dict[str, Any]:
        """Plan one bounded, executable PubMed search for a literature task."""
        self.refresh_runtime_config_if_needed()
        prompt = """You are the PI responsible for planning a PubMed search.

Return JSON only with this contract:
{
  "primary_query": "one executable PubMed query",
  "alternative_queries": ["zero to two executable alternative queries"],
  "rationale": "brief reason for the decomposition"
}

Rules:
- Decompose the evidence question into independently searchable concepts.
- Use OR within synonymous concepts. Do not make every contextual concept a
  mandatory AND clause or use one strict all-concepts query as the sole strategy.
- Add species, tissue, disease, or model restrictions only when the question
  requires them.
- Return at most three distinct queries in total. Do not assess whether the
  resulting evidence will be scientifically sufficient.

Dynamic request:
""" + json.dumps({
            "mode": str(mode or "general")[:80],
            "topic": str(topic or "")[:4000],
            "context": str(context or "")[:8000],
            "project_question": str(getattr(state, "initial_instruction", "") or "")[:2000],
        }, ensure_ascii=False)
        response = await self.chat_without_history(prompt, temperature=0.2)
        parsed = self._safe_parse_json(response, default={})
        if not isinstance(parsed, dict):
            raise ValueError("PI literature search plan was not a JSON object")
        primary_value = parsed.get("primary_query")
        primary = primary_value.strip() if isinstance(primary_value, str) else ""
        alternatives = parsed.get("alternative_queries")
        if (
            not primary
            or not isinstance(alternatives, list)
            or len(alternatives) > 2
            or any(not isinstance(value, str) or not value.strip() for value in alternatives)
        ):
            raise ValueError("PI literature search plan is missing executable queries")
        queries = []
        seen = set()
        for value in [primary, *alternatives]:
            if not isinstance(value, str) or not value.strip():
                continue
            query = value.strip()
            key = re.sub(r"\s+", " ", query).lower()
            if key in seen:
                raise ValueError("PI literature search plan contains duplicate queries")
            seen.add(key)
            queries.append(query)
        if not queries:
            raise ValueError("PI literature search plan contained no executable query")
        return {
            "primary_query": queries[0],
            "alternative_queries": queries[1:3],
            "rationale": str(parsed.get("rationale") or "")[:1000],
        }

    async def review_literature_search(
        self,
        *,
        topic: str,
        context: str,
        articles: List[Dict[str, Any]],
        search_history: List[Dict[str, Any]],
        remaining_budget_seconds: float,
        state: Optional[AnalysisState] = None,
        mode: str = "general",
    ) -> Dict[str, Any]:
        """Review retrieved inventory and decide whether one more query is useful."""
        self.refresh_runtime_config_if_needed()
        valid_articles = [a for a in articles if isinstance(a, dict)]
        retained_articles = valid_articles[-60:]
        article_inventory = []
        for article in retained_articles:
            abstract = str(article.get("abstract") or "")
            article_inventory.append({
                "pmid": str(article.get("pmid") or ""),
                "title": str(article.get("title") or "")[:500],
                "abstract": abstract[:2000],
                "abstract_source_chars": len(abstract),
                "abstract_truncated": len(abstract) > 2000,
                "year": str(article.get("year") or ""),
                "source": str(article.get("journal") or article.get("source") or "")[:300],
            })
        prompt = """You are the PI reviewing an in-progress PubMed search.

Return JSON only with this contract:
{
  "search_exhausted": true,
  "evidence_strength": "strong|moderate|sparse|contradictory|insufficient|unassessed",
  "reasoning": "what was searched and why to stop or continue",
  "refined_query": "one executable PubMed query, or empty when stopping",
  "missing_aspects": ["bounded missing aspect"]
}

Rules:
- A successful zero-result query must still be reviewed. It is unassessed unless
  you can assess the search itself; it never proves that no relevant literature exists.
- You may stop with sparse or unknown evidence. Request one different executable
  query only when it is useful and fits the remaining budget.
- To continue, missing_aspects must name the concrete evidence gap the next query
  addresses. It may restate the existing gap and need not be new each round, but a
  refined_query that repeats a previous query is not a continuation. Without a
  concrete gap the host may record no unresolved target and stop the search.
- Use OR for synonyms and avoid turning all context into mandatory AND filters.
- Judge scientific coverage yourself; the host validates only this response shape.

Dynamic request:
""" + json.dumps({
            "mode": str(mode or "general")[:80],
            "topic": str(topic or "")[:4000],
            "context": str(context or "")[:8000],
            "remaining_budget_seconds": max(0.0, float(remaining_budget_seconds)),
            "search_history": list(search_history or [])[-20:],
            "article_inventory_counts": {
                "source": len(valid_articles),
                "retained": len(retained_articles),
                "omitted": max(0, len(valid_articles) - len(retained_articles)),
            },
            "articles": article_inventory,
            "project_question": str(getattr(state, "initial_instruction", "") or "")[:2000],
        }, ensure_ascii=False)
        response = await self.chat_without_history(prompt, temperature=0.2)
        parsed = self._safe_parse_json(response, default={})
        if not isinstance(parsed, dict) or not isinstance(parsed.get("search_exhausted"), bool):
            raise ValueError("PI literature search review was not readable")
        strength_value = parsed.get("evidence_strength")
        strength = strength_value.strip().lower() if isinstance(strength_value, str) else ""
        allowed = {"strong", "moderate", "sparse", "contradictory", "insufficient", "unassessed"}
        if strength not in allowed:
            raise ValueError("PI literature search review has invalid evidence strength")
        reasoning = parsed.get("reasoning")
        refined_value = parsed.get("refined_query")
        refined = refined_value.strip() if isinstance(refined_value, str) else ""
        missing = parsed.get("missing_aspects")
        if (
            not isinstance(reasoning, str)
            or not isinstance(refined_value, str)
            or not isinstance(missing, list)
            or any(not isinstance(item, str) for item in missing)
        ):
            raise ValueError("PI literature search review has an invalid response shape")
        if not parsed["search_exhausted"] and not refined:
            raise ValueError("PI literature search review requested continuation without a query")
        return {
            "search_exhausted": parsed["search_exhausted"],
            "evidence_strength": strength,
            "reasoning": reasoning[:2000],
            "refined_query": refined,
            "missing_aspects": [item[:300] for item in missing[:10]],
        }

    async def review_deep_research_coverage(
        self,
        *,
        topics: List[str],
        report: str,
        state: Optional[AnalysisState] = None,
    ) -> List[str]:
        """Return original topic strings that need bounded PubMed follow-up."""
        self.refresh_runtime_config_if_needed()
        report_text = str(report or "")
        retained_report = report_text[:12000]
        prompt = """You are the PI reviewing coverage of a Deep Research report.
Return JSON only as {"topics_needing_followup": ["exact original topic"]}.
Select only original topics whose evidence coverage needs PubMed follow-up.

Dynamic request:
""" + json.dumps({
            "topics": [str(topic)[:2000] for topic in topics[:10]],
            "report": retained_report,
            "report_source_chars": len(report_text),
            "report_retained_chars": len(retained_report),
            "report_truncated": len(retained_report) < len(report_text),
            "project_question": str(getattr(state, "initial_instruction", "") or "")[:2000],
        }, ensure_ascii=False)
        response = await self.chat_without_history(prompt, temperature=0.2)
        parsed = self._safe_parse_json(response, default={})
        values = parsed.get("topics_needing_followup") if isinstance(parsed, dict) else None
        originals = {str(topic): str(topic) for topic in topics}
        if (
            not isinstance(values, list)
            or any(not isinstance(value, str) or value not in originals for value in values)
        ):
            raise ValueError("PI Deep Research coverage review was not readable")
        return list(dict.fromkeys(originals[value] for value in values))

    async def plan_supplementary_analysis(
        self, state: AnalysisState, user_request: str, context: str
    ) -> Dict[str, Any]:
        """Plan supplementary analysis tasks based on user's request at a HITL point.

        Args:
            state: Current analysis state
            user_request: User's free-text description of what additional analysis they want
            context: "annotation", "direction" or "round" - which HITL checkpoint

        Returns:
            Dict with keys: bioinformatics_tasks, literature_topics, summary
        """
        # The round checkpoint used to fall into the `direction` branch, so the PI
        # was told it was choosing research directions while the user was in fact
        # asking for more work on a round that had just finished — and it received
        # none of that round's results to plan against.
        if context == "annotation":
            context_desc = ("cell type annotation confirmation (the user wants more information "
                            "before confirming cluster annotations)")
        elif context == "round":
            context_desc = ("review of a completed analysis round (the round's results are already "
                            "reported; the user is asking for additional analysis on the SAME "
                            "research topic before the workflow moves on)")
        else:
            context_desc = ("research direction selection (the user wants more information before "
                            "choosing innovation directions)")

        round_context = ""
        if context == "round":
            last_round = state.round_results[-1] if state.round_results else None
            direction = (getattr(state, "current_round_direction", "") or "").strip()
            bits = []
            if direction:
                bits.append(f"- Research direction this round: {direction}")
            if last_round is not None:
                if last_round.pi_summary:
                    bits.append(f"- What this round concluded: {last_round.pi_summary[:1200]}")
                findings = list(last_round.bioinformatics_findings or [])[:10]
                if findings:
                    bits.append("- Bioinformatics findings already reported:\n"
                                + "\n".join(f"    - {str(f)[:300]}" for f in findings))
            if bits:
                round_context = "\n\nResults this request follows on from:\n" + "\n".join(bits)

        try:
            from ...services.adata_checkpoints import build_prompt_catalog_text

            adata_catalog = build_prompt_catalog_text(state)
        except Exception:
            adata_catalog = ""
        prompt = f"""You are the PI Agent coordinating a supplementary analysis requested by the user.

{adata_catalog}

Current analysis checkpoint: {context_desc}

User's request for additional analysis:
"{user_request}"

Current analysis state:
- Round: {state.current_round}
- Phase: {state.analysis_phase}
- Clusters annotated: {len(state.annotation_state.cluster_annotations) if state.annotation_state else 0}
{round_context}

Based on the user's request, plan specific supplementary analysis tasks.
Return a JSON object with these keys (empty lists for agents that don't need to run):
{{
    "bioinformatics_tasks": ["task1", "task2"],
    "literature_topics": ["topic1"],
    "summary": "Brief explanation of what will be analyzed",
    "adata_source": null
}}

Keep tasks focused and actionable. The user is waiting for results to make a decision,
so prioritize speed - plan only the minimum necessary analysis."""

        response = await self.chat(prompt)
        plan = self._safe_parse_json(response, default={})
        if not plan or not isinstance(plan, dict):
            plan = {
                "bioinformatics_tasks": [user_request],
                "literature_topics": [],
                "summary": user_request,
            }
        normalized_plan = normalize_supplementary_plan(
            plan,
            user_request=user_request,
        )
        logger.info(
            "[PI] Supplementary analysis plan: %s",
            normalized_plan["summary"][:100],
        )
        return normalized_plan

    async def plan_agent_tasks(
        self,
        agent_name: str,
        original_tasks: List[str],
        completed_results: Dict[str, List[str]],
        overall_strategy: str = "",
        research_objective: str = "",
        state: Optional[AnalysisState] = None,
    ) -> List[str]:
        """Dynamically refine tasks for an agent based on already-completed results.

        Uses self.chat() to accumulate context within the round, building a
        coherent chain of thought across successive agent planning calls.

        Args:
            agent_name: Name of the target agent (e.g., "pathology", "bioinformatics")
            original_tasks: Tasks originally assigned by PI planning
            completed_results: Dict of findings from already-completed agents
            overall_strategy: Overview/strategy string for context
            research_objective: The project's research objective
            state: Optional AnalysisState for data availability context

        Returns:
            Refined list of task strings. Falls back to original_tasks on error.
        """
        if not completed_results:
            return original_tasks

        results_summary = self._format_completed_results(completed_results)

        data_summary = state.build_experimental_design_summary() if state else "Not available"
        task_contract = ""
        if agent_name.strip().lower() == "literature":
            task_contract = """
For Literature Agent tasks:
- Return 1-3 self-contained, answerable biomedical literature questions.
- Keep one principal claim, mechanism, or evidence question per task.
- State whether the task seeks direct matched-model evidence or related mechanistic evidence.
- Do not copy truncated findings or the full experimental background into a task.
- Experimental context may disambiguate the question but must not become a list of mandatory filters.
"""

        prompt = f"""You are the PI coordinating a multi-agent analysis.

## Research Objective
{research_objective}

## Species
{state.species if state else "Not specified"}

## Available Data
{data_summary}

## Overall Strategy
{overall_strategy or "Not available"}

## Completed Agent Results (this round)
{results_summary}

## Original Tasks for {agent_name.capitalize()} Agent
{chr(10).join(f"- {t}" for t in original_tasks)}

Based on the completed results, refine the tasks for the {agent_name} agent.
You may: keep tasks unchanged, add specific focus areas, modify tasks to leverage
insights, or add cross-referencing instructions.
Ensure refined tasks are grounded in the available data. Do NOT add tasks requiring data that is not available.
{task_contract}

Return a JSON object:
{{
    "refined_tasks": ["task1", "task2", ...]
}}

Keep tasks actionable and specific. Do NOT remove core tasks unless truly unnecessary."""

        try:
            response = await self.chat(prompt, temperature=0.3)
            result = self._safe_parse_json(response, default={})
            refined = result.get("refined_tasks", [])
            if refined and isinstance(refined, list) and all(isinstance(t, str) for t in refined):
                logger.info(
                    f"[PI] Dynamic planning refined {len(original_tasks)} -> "
                    f"{len(refined)} tasks for {agent_name}"
                )
                return refined
        except UpstreamExhaustedError:
            # Returning the unrefined list here is indistinguishable from PI
            # deciding not to refine, and the caller has already told the user
            # that refinement is under way. Let the node's LLM-failure gate
            # offer retry/skip instead.
            raise
        except Exception as e:
            logger.warning(f"[PI] Dynamic planning failed for {agent_name}: {e}")

        return original_tasks

    async def plan_deep_research_tasks(
        self,
        topics: List[str],
        completed_results: Dict[str, List[str]],
        overall_strategy: str = "",
        research_objective: str = "",
        state: Optional[AnalysisState] = None,
    ) -> Dict[str, Any]:
        """Decide whether literature research is complex enough to split into
        multiple independent Deep Research (DR) sub-tasks.

        Returns ``{"decompose": bool, "tasks": [str, ...]}``. When ``decompose``
        is True the caller issues one DR call per task (serial, capped at 2).
        When False the caller merges all topics into a single DR call (legacy
        behavior). Falls back to ``{"decompose": False, "tasks": topics}`` on any
        parse/LLM error.
        """
        self.refresh_runtime_config_if_needed()
        MAX_DR_TASKS = 2

        results_summary = self._format_completed_results(completed_results) or "None yet."

        prompt = f"""You are the PI coordinating a literature review that will be \
executed with a Deep Research engine (each call autonomously runs multi-round \
web/literature search and synthesis).

## Research Objective
{research_objective}

## Overall Strategy
{overall_strategy or "Not available"}

## Completed Agent Results (this round)
{results_summary}

## Candidate Literature Topics
{chr(10).join(f"- {t}" for t in topics)}

        Decide whether this literature work truly REQUIRES splitting into TWO independent \
Deep Research tasks, or whether ONE comprehensive Deep Research query is sufficient.

DEFAULT to a single merged query (decompose=false). A single Deep Research call \
already runs multi-round web/literature search and synthesis internally, so it \
covers the vast majority of cases.

Set decompose=true ONLY when it is GENUINELY NECESSARY — i.e. the topics span TWO \
clearly distinct questions that each demand their own separate, deep investigation \
and cannot be adequately covered together. The bar for splitting is HIGH; when in \
doubt, prefer a single merged query.

Return a JSON object:
{{
    "decompose": true/false,
    "tasks": ["focused task 1", "focused task 2", ...]
}}

If decompose is true, provide EXACTLY 2 self-contained tasks (each a complete \
standalone research brief). If decompose is false, "tasks" may echo the candidate \
topics."""

        try:
            response = await self.chat(prompt, temperature=0.3)
            result = self._safe_parse_json(response, default={})
            decompose = bool(result.get("decompose", False))
            tasks = result.get("tasks", [])
            if not (isinstance(tasks, list) and all(isinstance(t, str) for t in tasks) and tasks):
                tasks = list(topics)
                decompose = False
            tasks = tasks[:MAX_DR_TASKS]
            # Decomposition only makes sense with 2+ tasks.
            if decompose and len(tasks) < 2:
                decompose = False
            logger.info(
                f"[PI] Deep Research planning: decompose={decompose}, "
                f"{len(tasks)} task(s)"
            )
            return {"decompose": decompose, "tasks": tasks}
        except UpstreamExhaustedError:
            # This degraded value is byte-identical to the caller's own "do not
            # decompose" default, so swallowing here erases the difference
            # between a considered decision and a dead upstream.
            raise
        except Exception as e:
            logger.warning(f"[PI] plan_deep_research_tasks failed: {e}")
            return {"decompose": False, "tasks": list(topics)}

    async def identify_data_needs(
        self,
        state: AnalysisState,
        round_result: RoundResult
    ) -> Dict[str, List[str]]:
        """
        Identify what additional data would help the analysis
        
        Args:
            state: Current analysis state
            round_result: Results from the current round
            
        Returns:
            Dict with lists of needed data by category
        """
        prompt = f"""
## Current Analysis State
Project: {state.name}
Round: {round_result.round_number}
Research Objective: {state.initial_instruction}

## Round Summary
{round_result.pi_summary}

## Key Findings
Pathology: {round_result.pathology_findings}
Bioinformatics: {round_result.bioinformatics_findings}
Biochemistry: {round_result.biochemistry_findings}

## Next Steps Planned
{round_result.next_steps}

Based on the current findings and planned next steps, what additional data would help deepen the analysis?

Please identify specific data needs in JSON format:
{{
    "pathology": [
        "Special staining selected from the stated image type and the feature that the study asks to measure",
        "Additional tissue sections from different regions",
        ...
    ],
    "biochemistry": [
        "Quantitative readouts directly tied to the stated research question",
        "Independent measurements for the main observed change",
        "Assay controls and orthogonal validation measurements",
        ...
    ],
    "other": [
        "Western blot for specific proteins",
        "qPCR validation of key genes",
        ...
    ]
}}

Only include data that would significantly help answer the research question.
If no additional data is needed, return empty lists.
"""
        
        response = await self.chat(prompt, temperature=0.3)

        # Use base class safe JSON parser
        data = self._safe_parse_json(response, default={})

        return normalize_data_needs(data)

    async def plan_bioinformatics_workflow(
        self,
        state: AnalysisState
    ) -> List[str]:
        """
        Plan the bioinformatics analysis workflow based on research goals
        
        Returns:
            List of high-level analysis steps to perform
        """
        # Build data availability info from unified data_files
        seq_files = [f for f in state.data_files if f.section == "sequencing"]
        data_info = []
        for f in seq_files:
            group = state.get_group_by_id(f.group_id)
            group_label = group.name if group else "Ungrouped"
            sample_label = f"Sample {f.sample_number}" if f.sample_number else ""
            label = f"{group_label} {sample_label}".strip()
            data_info.append(f"- {label} ({f.data_type}): {f.file_path}")

        # Determine analysis characteristics
        seq_group_ids = set(f.group_id for f in seq_files if f.data_type == DATA_TYPE_SCRNASEQ and f.group_id)
        has_multiple_groups = len(seq_group_ids) > 1
        has_velocity = any(f.data_type == "loom" for f in seq_files)

        # Experimental design summary
        design_summary = state.build_experimental_design_summary()
        sample_design_facts = sequencing_design_instruction(state)

        prompt = f"""
## Project Information
Project Name: {state.name}
Research Objective: {state.initial_instruction}

## Experimental Design
{design_summary}

## Measured Sequencing-Design Facts
{sample_design_facts or "No additional design facts."}

## Uploaded Sequencing Data
{chr(10).join(data_info) if data_info else "No sequencing data uploaded"}

## Data Characteristics
- Multiple groups for comparison: {"Yes (" + str(len(seq_group_ids)) + " groups), differential/comparative analysis required" if has_multiple_groups else "Single group only"}
- RNA velocity data: {"Yes, cell trajectory analysis possible" if has_velocity else "No"}

Please plan the single-cell sequencing analysis workflow for this project. Return an ordered list of analysis steps.
Note: The first step must be loading data.
{"If multiple groups exist, preserve explicit group/sample labels, assess the uncorrected representation, and let the PI decide whether integration or correction is appropriate for the measured design." if has_multiple_groups else ""}

Format requirement: Return a JSON array, each element is a brief description of an analysis step.
Example: ["Load data", "Quality control", "Normalization", ...]

Return only the JSON array, no other content.
"""

        response = await self.chat(prompt, temperature=0.3)

        try:
            json_match = re.search(r'\[[\s\S]*\]', response)
            if json_match:
                steps = loads_llm_json(json_match.group())
                if isinstance(steps, list):
                    return steps
        except json.JSONDecodeError:
            pass

        # Default workflow if parsing fails
        default_steps = [
            "Load data and view basic information",
            "Quality control: filter low-quality cells and genes",
            "Data normalization and log transformation",
            "Identify highly variable genes",
            "PCA dimensionality reduction",
            "Build neighbor graph and UMAP visualization",
            "Leiden clustering",
            "Identify marker genes for each cluster",
            "Cell type annotation",
        ]

        if has_multiple_groups:
            default_steps.extend([
                "Multi-group differential expression analysis",
                "Pathway enrichment analysis",
                "Cell proportion comparison across groups"
            ])

        if has_velocity:
            default_steps.append("RNA velocity analysis")

        return default_steps
