"""PI review mixin for DetailedReportGenerator."""
from typing import Dict, Any, List, Optional

from backend.constants import NO_OUTPUT_TOKEN_CAP
from backend.utils.report_html import _safe_parse_json


class PIReviewMixin:
    """Provides PI review methods for report generation."""

    @staticmethod
    def _empty_analysis_summary() -> Dict[str, Any]:
        """Return an empty analysis summary with the expected schema."""
        return {
            "analysis_approach": "",
            "methodology_overview": "",
            "workflow_summary": "",
            "key_results": "",
            "figure_descriptions": {},
            "parameters_used": {},
        }

    async def _pi_comprehensive_review(
        self,
        code_digest: str,
        figure_images: Dict[str, str],
        table_summaries: Dict[str, str],
        state: "AnalysisState",
        language: str,
        figure_method_context: str = "",
    ) -> Dict[str, Any]:
        """
        PI Agent performs a single comprehensive review of the entire analysis.

        Reads the complete code digest, views all figures via vision API, and reads
        table data. Writes a from-scratch summary covering analysis approach,
        workflow, and results.

        Returns analysis_summary dict compatible with downstream report generation.
        """
        import logging
        logger = logging.getLogger(__name__)

        # Build table context
        table_text = ""
        if table_summaries:
            table_parts = list(table_summaries.values())[:10]
            table_text = "\n\n".join(table_parts)

        # Build figure filename list for the prompt
        figure_filenames = list(figure_images.keys())
        figures_list = "\n".join(f"  {i+1}. {fname}" for i, fname in enumerate(figure_filenames))
        from .figure_discovery import publication_figure_metadata
        import json
        metadata = publication_figure_metadata(state.publication_figures, state=state)
        records = {item["id"]: item for item in metadata.values()}
        for item in records.values():
            details = item.get("analysis_metadata")
            if details:
                figures_list += (
                    f"\n{item['publication_name']} ({item['id']}) — producer-recorded analysis metadata: "
                    + json.dumps(details, ensure_ascii=False)
                )
        figures_list += (
            "\nUse registered analysis metadata for the corresponding figure's methods "
            "and inputs; preserve unknowns and reconcile conflicts with code. These "
            "records are producer declarations, not independent verification. For "
            "figures without metadata, infer from the available evidence as before."
        )

        # Collect all images for vision API
        all_images = list(figure_images.values())

        lang_instruction = "Write all content in English. analysis_approach 300-500 words, analysis_results 300-500 words."

        exploration_context = ""
        if state.exploration_report and hasattr(state.exploration_report, "research_direction_candidates") and state.exploration_report.research_direction_candidates:
            exploration_context += "### Initial Exploration Report (Possible Directions):\n"
            for idx, c in enumerate(state.exploration_report.research_direction_candidates):
                exploration_context += f"{idx+1}. {c.get('direction', '')}\n   Rationale: {c.get('rationale', '')}\n"

        if state.user_chosen_directions:
            exploration_context += "\n### User Selected Directions (Modifications):\n"
            for d in state.user_chosen_directions:
                exploration_context += f"- {d.get('direction', '')} (Notes: {d.get('notes', '')})\n"
        elif getattr(state, "user_chosen_direction", None):
            exploration_context += f"\n### User Selected Direction:\n- {state.user_chosen_direction}\n"

        if exploration_context:
            exploration_context = f"\n## Phase 1 Exploration & User Directions\n{exploration_context}\n"

        chat_review_context = ""
        if state.chat_analysis_reviews:
            reviews = []
            for review in state.chat_analysis_reviews[-10:]:
                reviews.append({
                    "review_id": review.get("id"),
                    "plan_key": review.get("plan_key"),
                    "request": str(review.get("request") or "")[:500],
                    "pi_status": review.get("status"),
                    "execution_incomplete": bool(review.get("execution_incomplete")),
                    "unexecuted_revision": review.get("unexecuted_revision"),
                    "cycles": [{
                        "executor_status": cycle.get("executor_status"),
                        "execution_ids": cycle.get("execution_ids") or [],
                        "review": cycle.get("review"),
                    } for cycle in review.get("cycles", [])],
                })
            chat_review_context = (
                "\n## Separate Chat Analysis Reviews\n"
                + json.dumps(reviews, ensure_ascii=False)
                + "\nThese Chat executions are separate from approved round plans. "
                "Reconcile their claims with the execution records; disclose "
                "step limits and unexecuted corrections.\n"
            )

        prompt = f"""You are a Principal Investigator. Your bioinformatics team has completed a single-cell RNA sequencing analysis. Below is the complete analysis notebook (all code and outputs in chronological order), along with all result figures and table data.

Your task: Read through the analysis code carefully from beginning to end, examine every attached figure, and review the table data. Then write a comprehensive summary FROM SCRATCH that demonstrates your deep understanding of the entire analysis.

## Research Project
Title: {state.name}
Objective: {state.initial_instruction}
{exploration_context}
## Complete Analysis Notebook (Code + Outputs)
{code_digest}

## Table Data Summaries
{table_text if table_text else "(No tables available)"}

## Version-bound notes for unregistered figures (not publication approval)
{figure_method_context or "None"}

## Result Figures ({len(figure_filenames)} figures attached for visual inspection)
{figures_list if figures_list else "(No figures available)"}

{self._build_score_definitions_context(state)}
{chat_review_context}

## Task
{lang_instruction}

Return a JSON object with this exact structure:
{{
    "analysis_approach": "Overall analysis strategy and scientific rationale. Explain: What was the overall analysis strategy? How was the analysis pipeline designed? What scientific questions guided the analysis? How did findings from earlier steps inform later analysis decisions? What was the rationale behind key methodological choices?",

    "analysis_workflow": "Complete step-by-step analysis pipeline. Write as a numbered list from raw data processing to final results. Include specific methods, tools, parameters, and software used at each step. Example: '1. Data loading: Read 10x Genomics data with sc.read_10x_h5(), loaded N cells × M genes...'",

    "analysis_results": "All key quantitative findings. Include: cell counts before/after filtering, number of clusters identified, cell types annotated, number of significant DEGs found, key pathways enriched, and any other quantitative results. Be specific with numbers.",

    "figure_descriptions": {{
        "filename.jpg": "Description of what this figure actually shows visually and its scientific significance (50-100 words per figure)"
    }},

    "parameters_used": {{
        "parameter_name": "value and brief rationale"
    }},

    "score_definitions": [
        {{"score_name": "name", "method": "computation method", "description": "what it measures", "gene_list_source": "source of genes"}}
    ]
}}

IMPORTANT:
- Read the code carefully to understand the COMPLETE analysis pipeline
- For analysis_approach, explain the THINKING behind the analysis — not just what was done, but WHY
- For analysis_workflow, be specific about methods and parameters (e.g., "Leiden clustering at resolution=0.8" not just "clustering")
- For analysis_results, include ALL quantitative results you can find in the code outputs
- For figure_descriptions, describe what you actually SEE in each attached figure
- For parameters_used, list key analysis parameters from the code (resolution, n_neighbors, thresholds, etc.)
- For score_definitions, identify ALL scoring/enrichment computations in the code and document what each score measures and how it was computed
"""

        try:
            if all_images:
                response = await self._chat_with_vision_fallback(
                    text_prompt=prompt, images=all_images[:20],
                    temperature=0.3, max_tokens=NO_OUTPUT_TOKEN_CAP, request_timeout=600.0,
                )
            else:
                response = await self._pi_chat(prompt, temperature=0.3, max_tokens=NO_OUTPUT_TOKEN_CAP)
        except Exception as e:
            logger.exception("PI comprehensive review failed")
            return self._empty_analysis_summary()

        # Parse JSON response
        try:
            result = _safe_parse_json(response)
            if result:
                analysis_approach = result.get("analysis_approach", "")
                analysis_workflow = result.get("analysis_workflow", "")
                analysis_results = result.get("analysis_results", "")
                figure_descriptions = result.get("figure_descriptions", {})
                parameters_used = result.get("parameters_used", {})
                # Map to backward-compatible schema
                return {
                    "analysis_approach": analysis_approach,
                    "methodology_overview": f"{analysis_approach}\n\n{analysis_workflow}",
                    "workflow_summary": analysis_workflow,
                    "key_results": analysis_results,
                    "figure_descriptions": figure_descriptions if isinstance(figure_descriptions, dict) else {},
                    "parameters_used": parameters_used if isinstance(parameters_used, dict) else {},
                }
        except Exception as e:
            logger.exception("Failed to parse PI comprehensive review response")

        # Fallback: use raw response as methodology_overview
        fallback = self._empty_analysis_summary()
        fallback["methodology_overview"] = response[:3000] if response else ""
        return fallback

    async def _pi_review_analysis(
        self,
        state: "AnalysisState",
        analysis_record: Dict[str, Any],
        findings: Dict[str, Any],
        existing_figures: List[Dict[str, Any]],
        existing_tables: List[Dict[str, Any]],
        language: str
    ) -> Dict[str, Any]:
        """
        PI Agent performs comprehensive review of the bioinformatics analysis.
        Reads the analysis notebook (.ipynb) directly, views figures via vision API,
        and reads table data. Produces a from-scratch summary of analysis approach,
        workflow, and results in a single comprehensive review call.

        Returns analysis_summary dict for downstream report generation.
        """
        import logging
        logger = logging.getLogger(__name__)

        # Step 1: Read notebook directly
        await self._report_progress(17, "Reading analysis notebook...")
        notebook_cells = self._read_notebook(state)

        if not notebook_cells:
            logger.warning("No notebook cells found; method recovery relies on retained figure/table evidence")

        logger.info(f"Read {len(notebook_cells)} code cells from notebook")

        # Step 2: Build chronological code digest
        await self._report_progress(19, "Building code digest...")
        code_digest = self._build_notebook_digest(notebook_cells)
        logger.info(f"Built code digest: {len(code_digest)} chars")

        # Step 3: Load figure images for vision API
        await self._report_progress(21, "Loading figure images...")
        figure_images = self._prepare_figure_images(existing_figures)

        # Step 4: Load table summaries
        table_summaries = self._prepare_table_summaries(existing_tables, analysis_state=state)

        # Step 5: Single comprehensive PI review
        await self._report_progress(23, "PI Agent reviewing complete analysis from scratch...")
        analysis_summary = await self._pi_comprehensive_review(
            code_digest, figure_images, table_summaries, state, language,
            figure_method_context="\n".join(
                f"{figure['filename']}: {figure['analysis_metadata']}"
                for figure in existing_figures if figure.get("analysis_metadata")
            ),
        )

        logger.info(f"Comprehensive analysis review complete: "
                     f"approach={bool(analysis_summary.get('analysis_approach'))}, "
                     f"workflow={bool(analysis_summary.get('workflow_summary'))}, "
                     f"results={bool(analysis_summary.get('key_results'))}")
        return analysis_summary
